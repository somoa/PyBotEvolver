"""HTTP server of the Swarm Studio. Standard library only.

    GET    /?token=T                      the page. The token becomes a cookie
    GET    /api/catalogue                 tools, tasks, examples and words to complete
    POST   /api/write                     {tool, values}: the code of a tool
    POST   /api/analyse                   {cells: [{id, code}]}: what each makes and needs
    POST   /api/preview                   {setup}: the robots of the Experiment form, before anything has run
    GET    /api/notebooks                 notebooks in the folder
    POST   /api/notebooks                 {name, example}: a new one
    GET    /api/notebooks/NAME            {notebook, version, kernel}
    PUT    /api/notebooks/NAME            {notebook, version, seen}: save
    DELETE /api/notebooks/NAME
    POST   /api/notebooks/NAME/rename     {name}
    POST   /api/notebooks/NAME/run        {cells: [{id, code, goal}]}
    POST   /api/notebooks/NAME/interrupt, /restart, /complete {code}, /inspect {code}
    GET    /api/notebooks/NAME/events?since=N    waits for something to happen
    GET    /api/notebooks/NAME/download, /script the file, as .ipynb or .py

The code in a notebook can do anything that the person who started the server can do. So the server listens to this
computer only, unless told otherwise, and answers only to browsers that opened it with its secret token.
"""
from __future__ import annotations

import hmac
import importlib.util
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import traceback
from http.cookies import CookieError, SimpleCookie
from http.server import ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote, unquote, urlsplit

from ..web import server as lab
from ..web import tasks
from . import api as reference
from . import coach, files, library, links, tools
from .files import FileError, Folder

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
SHARED = ("arena.js", "chart.js")           # parts of the Swarm Lab's page
MAX_BODY = 200_000_000                      # notebooks keep their recordings
MAX_EVENTS = 4000
WAIT = 20.0                                 # seconds that a request for events may wait
KINDS = ("sensor", "actuator", "robot", "environment", "evaluation", "controller", "network", "population", "policy", "executor")


class KernelProcess:
    """The process that runs the code of one notebook, and what it has said."""

    def __init__(self, folder: str):
        self.folder = folder
        self.changed = threading.Condition()
        self.events: List[Dict[str, Any]] = []
        self.last = 0                       # number of the newest event
        self.count = 0                      # cells run so far
        self.waiting: List[Dict[str, Any]] = []
        self.running: Optional[str] = None
        self.job: Dict[str, Any] = {}       # the newest one that has started
        self.ran: Dict[str, Dict[str, Any]] = {}      # cells whose work Python still has: {code, n}
        self.seen = 0                       # the page has saved everything up to here
        self.replies: Dict[int, Any] = {}
        self.questions = 0
        self.process: Optional[subprocess.Popen] = None
        self.state = "off"

    # -- process -----------------------------------------------------------------------------
    def start(self) -> None:
        with self.changed:
            if self.process is not None:
                return
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            env = dict(os.environ, MPLBACKEND="module://pybotevolver.studio.figures", PYTHONUNBUFFERED="1",
                       OBJC_DISABLE_INITIALIZE_FORK_SAFETY="YES",      # macOS: evolution makes its workers with fork
                       PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
            self.process = p = subprocess.Popen(
                [sys.executable, "-m", "pybotevolver.studio.kernel"], cwd=self.folder, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            self.state = "starting"
            self._add(dict(type="state"))
        threading.Thread(target=self._listen, args=(p,), daemon=True).start()
        threading.Thread(target=self._errors, args=(p,), daemon=True).start()

    def _tell(self, **command) -> None:
        try:
            self.process.stdin.write((json.dumps(command) + "\n").encode())
            self.process.stdin.flush()
        except (OSError, ValueError, AttributeError):
            pass                            # it has just ended: _listen takes care of that

    def _listen(self, p) -> None:
        for raw in p.stdout:
            event = json.loads(raw)
            with self.changed:
                if p is not self.process:
                    return
                kind = event["type"]
                if kind == "reply":
                    self.replies[event.pop("id")] = event
                    self.changed.notify_all()
                    continue
                if kind == "ready":
                    self.state = "ready"
                if kind == "done":
                    event.update(n=self.job["n"], code=self.job["code"])
                    self.ran.pop(event["cell"], None)
                    if event["ok"]:
                        self.ran[event["cell"]] = dict(code=event["code"], n=event["n"])
                self._add(event)
                if kind == "done":
                    self.running = None
                    if not event["ok"]:
                        self._forget_waiting()
                if kind in ("ready", "done"):
                    self._next()
        p.wait()
        with self.changed:
            if p is not self.process:
                return                      # it was restarted
            self.process, self.state, self.ran = None, "off", {}
            if self.running:
                self._add(dict(type="error", cell=self.running, name="Python stopped", traceback="", line=None,
                               value="It ended unexpectedly, perhaps because it ran out of memory. Its variables are gone. "
                                     "Run the cells again from the top."))
                self._add(dict(type="done", cell=self.running, ok=False, seconds=None, variables=[]))
                self.running = None
            self._forget_waiting()
            self._add(dict(type="state"))

    def _errors(self, p) -> None:
        """What C code, worker processes and Python itself print."""
        for raw in p.stderr:
            with self.changed:
                if p is self.process and self.running:
                    self._add(dict(type="stream", cell=self.running, name="stderr", text=raw.decode(errors="replace")))

    # -- events (all with the lock held) -----------------------------------------------------------
    def _add(self, event: Dict[str, Any]) -> None:
        if event["type"] == "display":      # it takes the place of its older version
            self.events = [e for e in self.events if not (e["type"] == "display" and e["place"] == event["place"]
                                                          and e["cell"] == event["cell"] and e["run"] == self.count)]
            event["run"] = self.count
        self.last += 1
        event["seq"] = self.last
        if event["type"] in ("state", "ready"):
            event["state"] = self.state
        self.events.append(event)
        if len(self.events) > MAX_EVENTS:
            starts = [k for k, e in enumerate(self.events) if e["type"] == "start"]
            old = [k for k in starts if k >= MAX_EVENTS // 4]
            if old:                         # forget whole cells
                self.events = self.events[old[0]:]
        self.changed.notify_all()

    def _next(self) -> None:
        if self.running is None and self.waiting and self.state == "ready":
            job = self.waiting.pop(0)
            self.running, self.count = job["id"], self.count + 1
            self.job = dict(job, n=self.count)
            self._add(dict(type="start", cell=job["id"], n=self.count))
            self._tell(op="run", cell=job["id"], code=job["code"], n=self.count, goal=job.get("goal"))

    def _forget_waiting(self) -> None:
        if self.waiting:
            self._add(dict(type="skipped", cells=[j["id"] for j in self.waiting]))
            self.waiting = []

    # -- requests ------------------------------------------------------------------------------
    def run(self, cells: List[Dict[str, str]]) -> None:
        self.start()
        with self.changed:
            new = {c["id"] for c in cells}
            self.waiting = [j for j in self.waiting if j["id"] not in new] + cells
            self._add(dict(type="queued", cells=[c["id"] for c in cells]))
            self._next()

    def interrupt(self) -> None:
        with self.changed:
            self._forget_waiting()
            if self.running:
                self._tell(op="interrupt")

    def ask(self, op: str, code: str, seconds: float = 2.0) -> Dict[str, Any]:
        with self.changed:
            if self.state != "ready":
                return {}
            self.questions += 1
            k = self.questions
            self._tell(op=op, id=k, code=code)
            self.changed.wait_for(lambda: k in self.replies, seconds)
            return self.replies.pop(k, {})

    def close(self) -> None:
        with self.changed:
            p, self.process, self.state, self.ran = self.process, None, "off", {}
            running, self.running = self.running, None
            if running:
                self._add(dict(type="done", cell=running, ok=False, seconds=None, variables=[]))
            self._forget_waiting()
            if p is not None:
                self._add(dict(type="state"))
        if p is not None:
            try:
                if hasattr(os, "killpg"):
                    os.killpg(p.pid, signal.SIGKILL)       # with the workers of its evolution
                else:
                    p.kill()
            except ProcessLookupError:
                pass
            p.wait()
            p.stdin.close()

    def restart(self) -> None:
        self.close()
        with self.changed:
            self.count = 0
            self._add(dict(type="restarted"))
        self.start()

    def wait(self, since: int, seconds: float) -> Dict[str, Any]:
        with self.changed:
            self.changed.wait_for(lambda: self.last > since, seconds)
            return dict(events=[e for e in self.events if e["seq"] > since], last=self.last, state=self.state)

    def describe(self) -> Dict[str, Any]:
        """For a page that opens now: ``since`` is the event before the oldest cell it may not have saved."""
        with self.changed:
            since, start = self.last, {}
            for e in self.events:
                if e["type"] == "start":
                    start[e["cell"]] = e["seq"]
                if e["seq"] > self.seen and e.get("cell") in start:
                    since = min(since, start[e["cell"]] - 1)
            known = next((e["variables"] for e in reversed(self.events) if e["type"] == "done"), [])
            return dict(state=self.state, since=since, running=self.running, waiting=[j["id"] for j in self.waiting],
                        variables=known if self.process else [], ran=dict(self.ran))


def component_words() -> List[str]:
    from ..registry import available
    return sorted({n for k in KINDS for n in available(k) if not n.startswith("_") and n != "ProgramController"})


class App:
    """Answers API requests; knows nothing about HTTP."""

    def __init__(self, folder: str):
        self.folder = Folder(folder)
        self.kernels: Dict[str, KernelProcess] = {}
        self.lock = threading.Lock()
        self.previews: Dict[str, Any] = {}
        self.rl = importlib.util.find_spec("torch") is not None

    def kernel(self, name: str) -> KernelProcess:
        self.folder.file(name)
        with self.lock:
            return self.kernels.setdefault(name, KernelProcess(self.folder.path))

    def catalogue(self):
        return dict(tools=tools.catalogue(), api=reference.catalogue(), lab=dict(tasks.catalogue(), rl=self.rl), words=component_words(),
                    examples=files.examples(), library=library.catalogue(), ideas=coach.IDEAS, folder=self.folder.path)

    def analyse(self, cells):
        return {c["id"]: links.analyse(c["code"]) for c in self._cells(cells)}

    def preview(self, setup):
        """Robots with a random network. The setup is cleaned as in the Swarm Lab, so this runs no code of a notebook."""
        from .lab import watch
        setup = tasks.clean_setup(setup)
        key = json.dumps(setup, sort_keys=True)
        if key not in self.previews:
            if len(self.previews) >= 12:
                self.previews.pop(next(iter(self.previews)), None)
            setup = dict(setup, method="evolution", training=None) if setup["method"] == "rl" else setup      # it looks the same
            self.previews[key] = watch(tasks.build_config(tasks.clean_setup(setup))).data()
        return self.previews[key]

    @staticmethod
    def _cells(cells):
        if not isinstance(cells, list) or not all(isinstance(c, dict) and isinstance(c.get("id"), str)
                                                  and isinstance(c.get("code"), str) for c in cells):
            raise FileError("Expected cells with their code")
        return cells

    def notebooks(self):
        with self.lock:
            active = {n for n, k in self.kernels.items() if k.process is not None}
        return [dict(x, active=x["name"] in active) for x in self.folder.list()]

    def open(self, name):
        kernel = self.kernel(name)
        described = kernel.describe()       # first, so that nothing is lost between the two
        return dict(name=name, notebook=self.folder.read(name), version=self.folder.version(name), kernel=described)

    def save(self, name, body):
        version = body.get("version")
        if not isinstance(version, str):
            version = self.folder.version(name)      # "keep mine"
        out = dict(version=self.folder.write(name, body.get("notebook"), version))
        if isinstance(body.get("seen"), int):
            self.kernel(name).seen = body["seen"]
        return out

    def create(self, body):
        if body.get("library") is None:
            return self.folder.create(body.get("name"), body.get("example"))
        example = library.find(body["library"])
        name = self.folder.free_name(body.get("name") or example["title"])
        self.folder.write(name, dict(cells=example["cells"], metadata={}))
        return name

    def rename(self, name, new):
        with self.lock:
            new = self.folder.rename(name, new)
            if name in self.kernels and new != name:
                self.kernels[new] = self.kernels.pop(name)
        return dict(name=new, version=self.folder.version(new))

    def delete(self, name):
        self.folder.delete(name)
        with self.lock:
            kernel = self.kernels.pop(name, None)
        if kernel:
            kernel.close()

    def run(self, name, cells):
        self.kernel(name).run([dict(id=c["id"], code=c["code"], goal=c.get("goal")) for c in self._cells(cells)])

    def close(self):
        with self.lock:
            kernels = list(self.kernels.values())
        for k in kernels:
            k.close()


class Handler(lab.Handler):
    app: App
    token: str

    def handle(self):
        try:
            super().handle()
        except ConnectionError:              # the browser closed a connection that it had kept
            pass

    def _allowed(self) -> bool:
        try:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get(self._cookie())
        except CookieError:
            cookie = None
        return cookie is not None and hmac.compare_digest(cookie.value.encode(), self.token.encode())

    def _cookie(self) -> str:
        return f"studio-{self.server.server_address[1]}"      # cookies do not tell ports apart

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if not 0 <= n <= MAX_BODY:
            self.close_connection = True
            raise FileError("This is too large", 413)
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw) if raw else {}
        except ValueError:
            raise FileError("Expected JSON")
        if not isinstance(data, dict):
            raise FileError("Expected a JSON object")
        return data

    def do_PUT(self):
        self._handle("PUT")

    def _handle(self, verb: str):
        try:
            url = urlsplit(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if verb == "GET" and url.path == "/" and "token" in query:
                if hmac.compare_digest(query["token"].encode(), self.token.encode()):
                    self.send_response(303)
                    self.send_header("Location", "/")
                    self.send_header("Set-Cookie", f"{self._cookie()}={self.token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=2592000")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
            if not self._allowed():
                self.close_connection = True        # the body has not been read
                if url.path.startswith("/api/"):
                    return self._json(dict(error="Open the Swarm Studio with the address that it printed when it started."), 403)
                return self._send(b"<!doctype html><title>Swarm Studio</title><p>Open the Swarm Studio with the full address that it "
                                  b"printed in the terminal when it started. It ends in <code>?token=...</code>", "text/html; charset=utf-8", 403)
            # a page of another site cannot send this header, so it cannot run code here with the visitor's cookie
            if verb != "GET" and self.headers.get("X-Studio") != "1":
                self.close_connection = True
                raise FileError("Missing header", 403)
            if url.path.startswith("/api/"):
                return self._api(verb, [unquote(p) for p in url.path[5:].strip("/").split("/")], query, self._body() if verb != "GET" else {})
            if verb == "GET":
                return self._static(url.path)
            raise FileError("Not found", 404)
        except FileError as e:
            self._json(dict(error=str(e)), e.status)
        except ValueError as e:                      # settings that make no sense
            self._json(dict(error=str(e)), 400)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self._json(dict(error="Something went wrong on the server. The terminal has the details."), 500)

    def _static(self, path: str):
        name = "index.html" if path == "/" else path[len("/static/"):] if path.startswith("/static/") else ""
        folder = lab.STATIC if name in SHARED else STATIC
        if name not in os.listdir(folder):
            raise FileError("Not found", 404)
        kinds = dict(js="text/javascript", css="text/css", html="text/html", svg="image/svg+xml")
        with open(os.path.join(folder, name), "rb") as f:
            self._send(f.read(), kinds.get(name.rpartition(".")[2], "text/plain") + "; charset=utf-8")

    def _api(self, verb, path, query, body):
        app = self.app
        route = (verb, path[0], len(path))
        if route == ("GET", "catalogue", 1):
            return self._json(app.catalogue())
        if route == ("POST", "write", 1):
            return self._json(tools.write(body.get("tool"), body.get("values")))
        if route == ("POST", "analyse", 1):
            return self._json(app.analyse(body.get("cells")))
        if route == ("POST", "preview", 1):
            return self._json(app.preview(body.get("setup")))
        if route == ("GET", "notebooks", 1):
            return self._json(app.notebooks())
        if route == ("POST", "notebooks", 1):
            return self._json(dict(name=app.create(body)), 201)
        if path[0] == "notebooks" and len(path) == 2:
            name = path[1]
            if verb == "GET":
                return self._json(app.open(name))
            if verb == "PUT":
                return self._json(app.save(name, body))
            if verb == "DELETE":
                app.delete(name)
                return self._json(dict(ok=True))
        if path[0] == "notebooks" and len(path) == 3:
            name, what = path[1:]
            if verb == "GET" and what == "events":
                since = int(query.get("since", 0))
                return self._json(app.kernel(name).wait(since, min(WAIT, float(query.get("wait", WAIT)))))
            if verb == "GET" and what in ("download", "script"):
                notebook = app.folder.read(name)
                text = files.script(notebook) if what == "script" else json.dumps(notebook, ensure_ascii=False, indent=1)
                file = name + (".py" if what == "script" else ".ipynb")
                return self._send(text.encode(), "text/plain; charset=utf-8",
                                  extra=[("Content-Disposition", f"attachment; filename*=UTF-8''{quote(file)}")])
            if verb == "POST":
                if what == "rename":
                    return self._json(app.rename(name, body.get("name")))
                if what == "run":
                    app.run(name, body.get("cells"))
                    return self._json(dict(ok=True))
                if what in ("interrupt", "restart"):
                    getattr(app.kernel(name), what)()
                    return self._json(dict(ok=True))
                if what in ("complete", "inspect"):
                    return self._json(app.kernel(name).ask(what, str(body.get("code", ""))[:300]))
        raise FileError("Not found", 404)


def make_server(folder: str = "studio", host: str = "127.0.0.1", port: int = 8001, token: Optional[str] = None) -> ThreadingHTTPServer:
    """A server ready to ``serve_forever``. Its ``app`` attribute is the :class:`App` and ``token`` its secret."""
    app = App(folder)
    token = token or secrets.token_urlsafe(24)
    server = ThreadingHTTPServer((host, port), type("StudioHandler", (Handler,), {"app": app, "token": token}))
    server.daemon_threads = True
    server.app, server.token = app, token
    return server


def serve(folder: str = "studio", host: str = "127.0.0.1", port: int = 8001, open_browser: bool = True) -> None:
    server = make_server(folder, host, port)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
    url = f"http://{shown}:{server.server_address[1]}/?token={server.token}"
    print(f"PyBotEvolver Swarm Studio is running. Open this address (Ctrl+C to stop):\n\n    {url}\n", flush=True)
    print(f"Notebooks are saved in {server.app.folder.path}", flush=True)
    if host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: other computers can reach this. Anyone who has the address above can run any program on this "
              "computer as you.", flush=True)
    if not server.app.rl:
        print("Deep RL is off because PyTorch is not installed: pip install torch", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.5, webbrowser.open, [url]).start()

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...", flush=True)
    finally:
        server.app.close()
        server.server_close()
