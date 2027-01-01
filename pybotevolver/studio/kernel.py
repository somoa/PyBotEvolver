"""Runs the code of one notebook in its own process: ``python -m pybotevolver.studio.kernel``.

The server writes one JSON object per line to its standard input: ``{"op": "run", "cell", "code", "n", "goal"}``,
``{"op": "interrupt"}``, ``{"op": "complete", "id", "code"}`` or ``{"op": "inspect", "id", "code"}``. The kernel
answers on its standard output with events, also one per line, which the server passes on to the page:

    ready | stream {cell, name, text} | display {cell, place, data} | error {cell, name, value, traceback, line} |
    guide {cell, guide} | done {cell, ok, seconds, variables} | reply {id, ...}

``data`` maps MIME types to content, as in a Jupyter notebook. What the page draws itself has the type
``application/vnd.pybotevolver.<kind>+json``.
"""
from __future__ import annotations

import ast
import base64
import builtins
import io
import json
import linecache
import os
import queue
import re
import rlcompleter
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from typing import Optional

MIME = "application/vnd.pybotevolver.%s+json"
MAX_TEXT = 200_000            # characters that one cell may print


class Events:
    """Writes events to the server. Text is collected for a moment, so that many small prints are one event."""

    def __init__(self, fd: int):
        self.fd, self.lock, self.text = fd, threading.RLock(), []
        self.cell, self.printed, self.child = None, 0, False
        self.writer, self.interrupted = None, False      # the thread that is in the middle of an event
        if hasattr(os, "register_at_fork"):
            os.register_at_fork(after_in_child=self._forked)
        threading.Thread(target=self._flusher, daemon=True).start()

    def _forked(self) -> None:           # a worker process of an evolution must not write into the middle of an event
        self.lock, self.text, self.child = threading.RLock(), [], True

    def _flusher(self) -> None:
        while True:
            time.sleep(0.1)
            self.flush()

    def send(self, type: str, **data) -> None:
        if self.child:
            return
        with self.lock:
            self.flush()
            self._write(dict(type=type, **data))

    def _write(self, event) -> None:
        raw = memoryview((json.dumps(event, separators=(",", ":"), default=str) + "\n").encode())
        self.writer = threading.get_ident()
        try:
            while raw:
                raw = raw[os.write(self.fd, raw):]
        finally:
            self.writer = None
        if self.interrupted and threading.current_thread() is threading.main_thread():
            self.interrupted = False
            raise KeyboardInterrupt

    def write(self, name: str, text: str) -> None:
        if self.child:
            os.write(2, text.encode(errors="replace"))
            return
        with self.lock:
            room = MAX_TEXT - self.printed
            self.printed += len(text)
            if room <= 0:
                return
            if len(text) > room:
                text = text[:room] + "\n[This cell printed too much. The rest is left out.]\n"
            if self.text and self.text[-1][0] == name:
                self.text[-1][1].append(text)
            else:
                self.text.append((name, [text]))

    def flush(self) -> None:
        with self.lock:
            text, self.text = self.text, []
            for name, parts in text:
                self._write(dict(type="stream", cell=self.cell, name=name, text="".join(parts)))


class Stream(io.TextIOBase):
    encoding = "utf-8"

    def __init__(self, events: Events, name: str):
        self.events, self.kind = events, name

    def writable(self):
        return True

    def write(self, text):
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if text:
            self.events.write(self.kind, text)
        return len(text)

    def flush(self):
        pass

    def fileno(self):                    # for the programs that a cell starts
        return 2


class NoInput(io.TextIOBase):
    def readline(self, *a):
        raise RuntimeError("input() does not work here. Write the value in the cell instead")

    read = readline


def bundle(value) -> dict:
    """``value`` as MIME types and content."""
    if hasattr(value, "_studio_"):
        kind, data = value._studio_()
        return {MIME % kind: data, "text/plain": repr(value)}
    if type(value).__module__.startswith("matplotlib") and hasattr(value, "savefig"):
        return {"image/png": _png(value), "text/plain": repr(value)}
    out = {}
    try:
        both = value._repr_mimebundle_() if hasattr(value, "_repr_mimebundle_") and not isinstance(value, type) else None
        out.update((both[0] if isinstance(both, tuple) else both) or {})
        for mime, method in (("image/png", "_repr_png_"), ("image/svg+xml", "_repr_svg_"), ("text/markdown", "_repr_markdown_")):
            if mime not in out and hasattr(value, method) and not isinstance(value, type):
                x = getattr(value, method)()
                if x is not None:
                    out[mime] = x
    except Exception:
        out = {}                         # its text will do
    for k, v in out.items():
        if isinstance(v, bytes):
            out[k] = base64.b64encode(v).decode()
    if "text/plain" not in out:
        if isinstance(value, (dict, list, tuple, set)):
            from pprint import pformat
            out["text/plain"] = pformat(value, width=100, compact=True)[:MAX_TEXT]
        else:
            out["text/plain"] = repr(value)[:MAX_TEXT]
    return out


def _png(fig) -> str:
    out = io.BytesIO()
    fig.savefig(out, format="png", dpi=130, bbox_inches="tight")
    return base64.b64encode(out.getvalue()).decode()


def shell_lines(code: str) -> str:
    """Turn ``!command`` and ``%pip`` lines into Python and drop the magics that mean nothing here."""
    try:
        ast.parse(code)
        return code                      # plain Python, even if some text in it has lines that start with !
    except SyntaxError:
        pass
    out = []
    for line in code.split("\n"):
        m = re.match(r"(\s*)([!%])\s*(.+)", line)
        if not m:
            out.append(line)
            continue
        indent, mark, rest = m.groups()
        if mark == "%":
            word = rest.split()[0]
            if word == "matplotlib":
                out.append(indent + "pass")
                continue
            if word != "pip":
                out.append(f"{indent}raise NameError({'%' + word + ' is a Jupyter command that the Swarm Studio does not have'!r})")
                continue
        if re.match(r"pip3?\s", rest):
            rest = f'"{sys.executable}" -m {rest}'
        out.append(f"{indent}__shell__({rest!r})")
    return "\n".join(out)


class Kernel:
    def __init__(self, events: Events):
        self.events = events
        self.main = types.ModuleType("__main__")       # classes made in a cell can be found again here
        self.main.__dict__.update(__builtins__=builtins, display=self.display, __shell__=self.shell)
        self.hidden = set(self.main.__dict__)
        sys.modules["__main__"] = self.main
        self.space = self.main.__dict__
        self.known: dict = {}             # abilities of experiments seen before
        self.jobs: queue.Queue = queue.Queue()
        self.running = False
        self.places = 0
        self.drawn = set()               # places on the page used by this cell

    # -- output ----------------------------------------------------------------------------
    def display(self, *values) -> None:
        """Show values on the page, wherever in a cell."""
        for v in values:
            self.places += 1
            self.events.send("display", cell=self.events.cell, place=f"k{self.places}", data=bundle(v))

    def draw(self, value, place: str) -> None:
        self.drawn.add(place)
        self.events.send("display", cell=self.events.cell, place=place, data=bundle(value))

    def figures(self, *a, **k) -> None:
        """Show the Matplotlib figures that are open. This is ``plt.show()``."""
        plt = sys.modules.get("matplotlib.pyplot")
        for n in plt.get_fignums() if plt else []:
            fig = plt.figure(n)
            if fig.axes or fig.texts or fig.images:
                self.places += 1
                self.events.send("display", cell=self.events.cell, place=f"k{self.places}",
                                 data={"image/png": _png(fig), "text/plain": repr(fig)})
        if plt:
            plt.close("all")

    def shell(self, command: str) -> None:
        p = subprocess.Popen(command, shell=True, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace")
        try:
            for line in p.stdout:
                sys.stdout.write(line)
        except BaseException:
            p.terminate()
            raise
        finally:
            p.stdout.close()
            p.wait()
        if p.returncode:
            print(f"The command ended with an error (code {p.returncode})", file=sys.stderr)
        import importlib
        importlib.invalidate_caches()

    # -- running ---------------------------------------------------------------------------
    def run(self, cell: str, code: str, n: int, goal: Optional[str] = None) -> None:
        ev, start, ok = self.events, time.time(), True
        ev.cell, ev.printed, ev.interrupted, self.drawn = cell, 0, False, set()
        name = f"<cell {n}>"
        try:
            self.running = True
            try:
                question = re.fullmatch(r"\s*\??([\w.]+)\??\s*", code) if "?" in code else None
                if question:
                    print(self.inspect(question.group(1))["text"] or f"Nothing is called {question.group(1)}")
                else:
                    self._execute(shell_lines(code), code, name)
                self.figures()
                ev.flush()
                self._review(cell, code, goal)
            finally:
                self.running = ev.interrupted = False
        except KeyboardInterrupt:
            ok = False
            ev.send("error", cell=cell, name="Stopped", value="", traceback="", line=None)
        except SystemExit:
            pass
        except BaseException as e:
            ok = False
            self._explain(e, cell, name, code)
        try:
            if sys.modules.get("matplotlib.pyplot"):
                sys.modules["matplotlib.pyplot"].close("all")
            seen = self.variables()
        except Exception:
            seen = []
        ev.send("done", cell=cell, ok=ok, seconds=round(time.time() - start, 2), variables=seen)

    def _review(self, cell: str, code: str, goal: Optional[str]) -> None:
        """Try the program of the cell in a few situations, for the help under it."""
        if "by_hand" not in code:
            return
        try:
            from .coach import of_cell
            guide = of_cell(self.space, code, goal)
        except Exception:                # help must never turn a cell that works into one that does not
            return
        if guide:
            self.events.send("guide", cell=cell, guide=guide)

    def _execute(self, code: str, shown_code: str, name: str) -> None:
        linecache.cache[name] = (len(shown_code), None, [x + "\n" for x in shown_code.split("\n")], name)
        tree = ast.parse(code, name)
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr) and not shown_code.rstrip().endswith(";"):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, name, "exec"), self.space)
        if last is not None:
            value = eval(compile(last, name, "eval"), self.space)
            if value is not None:
                self.space["_"] = value
                chart = type(value).__module__.startswith("matplotlib") or (
                    isinstance(value, (list, tuple)) and value and type(value[0]).__module__.startswith("matplotlib"))
                if getattr(value, "_shown", None) not in self.drawn and not chart:   # figures are shown anyway
                    self.display(value)

    def _explain(self, e: BaseException, cell: str, name: str, code: str = "") -> None:
        line = None
        if isinstance(e, SyntaxError) and e.filename == name:
            line, text = e.lineno, "".join(traceback.format_exception_only(type(e), e))
        else:
            here = os.path.abspath(__file__)
            frames = [f for f in traceback.extract_tb(e.__traceback__) if os.path.abspath(f.filename) != here]
            own = [f for f in frames if f.filename == name]
            line = own[-1].lineno if own else None
            text = "Traceback (most recent call last):\n" + "".join(traceback.format_list(frames)) + \
                "".join(traceback.format_exception_only(type(e), e))
        try:
            from .hints import suggest
            hints = suggest(e, code, line, {k: v for k, v in self.space.items() if k not in self.hidden})
        except Exception:                # a hint must never hide the error
            hints = []
        self.events.send("error", cell=cell, name=type(e).__name__, value=str(e)[:2000], traceback=text[-20000:], line=line,
                         hints=hints)

    def loop(self) -> None:
        while True:
            job = self.jobs.get()
            self.run(job["cell"], job["code"], job["n"], job.get("goal"))

    # -- looking around ----------------------------------------------------------------------
    def variables(self) -> list:
        out = []
        for k, v in list(self.space.items()):
            if k.startswith("_") or k in self.hidden or isinstance(v, types.ModuleType):
                continue
            kind, about = type(v).__name__, ""
            made_here = getattr(v, "__module__", None) == "__main__"
            if isinstance(v, (types.FunctionType, type)):
                if not made_here:
                    continue             # imported
                kind = "class" if isinstance(v, type) else "function"
            elif callable(v) and not hasattr(v, "_studio_"):
                continue
            elif kind == "Config":
                ctrl = v.get("--controllers")
                kind = "program" if ctrl is not None and ctrl.classname() == "ProgramController" else "experiment"
                about = _about_experiment(v)
            elif kind == "Training":
                kind, about = "result", repr(v)
            elif hasattr(v, "shape") and hasattr(v, "dtype"):
                about = f"{' × '.join(map(str, v.shape)) or 'one number'}, {v.dtype}"
            else:
                try:
                    about = repr(v) if not isinstance(v, (list, dict, set, tuple)) or len(v) < 50 else f"{len(v)} items"
                except Exception:
                    about = ""
            out.append([k, kind, about[:160]])
            if kind in ("experiment", "program", "result"):
                out[-1].append(self.abilities(v.experiment if kind == "result" else v))
        return sorted(out)[:300]

    def abilities(self, cfg):
        """See :func:`lab.abilities`. None if the experiment does not work."""
        try:
            text = repr(cfg.to_dict())
            if text not in self.known:
                from .lab import abilities
                self.known[text] = abilities(cfg)
            return self.known[text]
        except Exception:
            return None

    def complete(self, text: str) -> dict:
        if "." not in text:              # the editor knows the words of Python itself
            return dict(names=sorted(k for k in list(self.space) if k.startswith(text) and not k.startswith("_") and k not in self.hidden))
        names, c = [], rlcompleter.Completer(self.space)
        for k in range(400):
            x = c.complete(text, k)
            if x is None:
                break
            names.append(x.rstrip("() "))
        base = text.rpartition(".")[0]
        names = [x[len(base) + 1:] for x in names]
        return dict(names=sorted({x for x in names if x and (not x.startswith("_") or text.rpartition(".")[2].startswith("_"))}))

    def inspect(self, text: str) -> dict:
        import inspect
        if not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", text):
            return dict(text="")
        first, *rest = text.split(".")
        if first not in self.space and not hasattr(builtins, first):
            return dict(text="")
        value = self.space.get(first, getattr(builtins, first, None))
        for name in rest:
            value = inspect.getattr_static(value, name) if not isinstance(value, types.ModuleType) else getattr(value, name)
        if callable(value):
            try:
                head = f"{text}{inspect.signature(value)}"
            except (TypeError, ValueError):
                head = text
            return dict(text=f"{head}\n\n{inspect.getdoc(value) or ''}".strip()[:4000])
        if kind_is_plain(value):
            return dict(text=f"{text} = {repr(value)[:300]}")
        return dict(text=f"{text}: {type(value).__name__}\n\n{(inspect.getdoc(type(value)) or '')[:1500]}".strip())


def kind_is_plain(v) -> bool:
    return isinstance(v, (int, float, str, bool, bytes)) or v is None


def _about_experiment(cfg) -> str:
    try:
        r, e, s = cfg["--robots"], cfg["--environment"], cfg.get("--evaluation")
        names = [f"{r.int('numberofrobots', 1)} × {r.classname()}", e.classname() or "EmptyEnvironment"]
        return ", ".join(names + ([s.classname()] if s is not None else []))
    except Exception:
        return ""


def commands(kernel: Kernel, stdin: int) -> None:
    """Reads what the server says, in a thread. It uses no Python file object, whose lock a fork could copy."""
    rest = b""
    while True:
        block = os.read(stdin, 1 << 16)
        if not block:                    # the server is gone
            os._exit(0)
        *lines, rest = (rest + block).split(b"\n")
        for raw in lines:
            c = json.loads(raw)
            if c["op"] == "run":
                kernel.jobs.put(c)
            elif c["op"] == "interrupt":
                if kernel.running:
                    if os.name == "posix":
                        os.kill(os.getpid(), signal.SIGINT)
                    else:
                        import _thread
                        _thread.interrupt_main()
            else:
                try:
                    answer = getattr(kernel, {"complete": "complete", "inspect": "inspect"}[c["op"]])(c["code"])
                except Exception:
                    answer = {}
                kernel.events.send("reply", id=c["id"], **answer)


def main() -> None:
    out, stdin = os.dup(1), os.dup(0)
    os.dup2(2, 1)                        # what C code and worker processes print must not mix with the events
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    sys.path.insert(0, os.getcwd())
    events = Events(out)
    kernel = Kernel(events)

    def interrupt(*_):
        if events.writer == threading.get_ident():
            events.interrupted = True    # half an event would confuse the server: finish it first
        elif kernel.running:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, interrupt)
    from . import display
    display.sink, display.show_figures = kernel.draw, kernel.figures
    sys.stdout, sys.stderr, sys.stdin = Stream(events, "stdout"), Stream(events, "stderr"), NoInput()
    threading.Thread(target=commands, args=(kernel, stdin), daemon=True).start()
    events.send("ready", python=sys.version.split()[0])
    kernel.loop()


if __name__ == "__main__":
    main()
