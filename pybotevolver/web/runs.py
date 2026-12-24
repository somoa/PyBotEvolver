"""The runs of the web app: a queue of training processes, each with its own folder."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from .tasks import clean_setup, default_name, task
from .worker import write_json

ACTIVE = ("queued", "running")
COMPARISON_RUNS = (5, 10, 20)      # how many times a comparison can train each setup


class RunError(Exception):
    """A request that cannot be done; ``status`` is the HTTP status to answer with."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _owner(client: str) -> str:
    return hashlib.sha256(client.encode()).hexdigest()[:32]


class Run:
    def __init__(self, folder: str, meta: Dict[str, Any]):
        self.folder, self.meta = folder, meta
        self.process: Optional[subprocess.Popen] = None
        with open(os.path.join(folder, "setup.json")) as f:
            self.setup: Dict[str, Any] = json.load(f)
        self.setup.setdefault("robot", "basic")  # runs from before there was a choice
        if self.setup["method"] == "evolution":
            self.setup["training"].setdefault("growth", 1)

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def state(self) -> str:
        return self.meta["state"]

    def save(self) -> None:
        write_json(os.path.join(self.folder, "run.json"), self.meta)

    def progress(self, since: int = 0) -> List[dict]:
        try:
            with open(os.path.join(self.folder, "progress.jsonl")) as f:
                lines = f.read().split("\n")[:-1]  # drops a line that is still being written
        except FileNotFoundError:
            return []
        return [json.loads(x) for x in lines[since:]]


class RunManager:
    """Starts, stops and lists runs. ``max_runs`` train at once and the others wait."""

    def __init__(self, data: str, max_runs: int = 2, workers: int = 0, max_minutes: float = 30,
                 per_visitor: int = 5):
        self.data = os.path.abspath(data)
        os.makedirs(self.data, exist_ok=True)
        self.max_runs = max(1, max_runs)
        self.workers = workers or max(1, (os.cpu_count() or 1) // self.max_runs)
        self.max_minutes, self.per_visitor = max_minutes, per_visitor
        self.lock = threading.RLock()
        self.runs: Dict[str, Run] = {}
        self.closing = threading.Event()
        self._load()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    # -- requests ----------------------------------------------------------------------------
    def create(self, client: str, data: Any) -> Run:
        if not client:
            raise RunError("Missing visitor id")
        try:
            setup = clean_setup(data)
        except ValueError as e:
            raise RunError(str(e))
        name = data.get("name")
        name = re.sub(r"\s+", " ", name).strip()[:60] if isinstance(name, str) else ""
        return self._add(client, setup, name or default_name(setup))

    def compare(self, client: str, ids: Any, runs: Any, same: Any) -> Run:
        """Queue a comparison: the setups of the runs ``ids``, each trained ``runs`` times again. With ``same``,
        all train on as much experience as the longest one."""
        if not client:
            raise RunError("Missing visitor id")
        if not isinstance(ids, list) or not 2 <= len(ids) <= 3 or not all(isinstance(i, str) for i in ids) or len(set(ids)) < len(ids):
            raise RunError("Choose two or three different runs to compare")
        if isinstance(runs, bool) or runs not in COMPARISON_RUNS or not isinstance(same, bool):
            raise RunError(f"The number of runs must be one of {', '.join(map(str, COMPARISON_RUNS))}")
        chosen = [self.training(i) for i in ids]
        if len({r.setup["task"] for r in chosen}) > 1:
            raise RunError("Only runs of the same task can be compared")
        about = task(chosen[0].setup["task"])["name"] + ", "          # the same for all, so it says nothing
        names = [r.meta["name"][len(about):] if r.meta["name"].startswith(about) else r.meta["name"] for r in chosen]
        names = [f"{n} (run {r.meta.get('number', 1)})" for n, r in zip(names, chosen)]
        names = [n if names.count(n) == 1 else f"{n} {r.id[:4]}" for n, r in zip(names, chosen)]
        setup = dict(method="comparison", task=chosen[0].setup["task"], runs=int(runs), same=same,
                     methods=[dict(name=n, setup=r.setup) for n, r in zip(names, chosen)])
        return self._add(client, setup, " vs ".join(names))

    def training(self, rid: str) -> Run:
        run = self.get(rid)
        if run.setup["method"] == "comparison":
            raise RunError("This is a comparison, not a training run", 404)
        return run

    def _add(self, client: str, setup: Dict[str, Any], name: str) -> Run:
        owner = _owner(client)
        with self.lock:
            active = sum(r.state in ACTIVE and r.meta["owner"] == owner for r in self.runs.values())
            if active >= self.per_visitor:
                raise RunError(f"You already have {active} runs waiting or training. Stop one first.", 429)
            compares = setup["method"] == "comparison"          # these have numbers of their own
            number = 1 + max([r.meta.get("number", 0) for r in self.runs.values() if r.meta["owner"] == owner
                              and (r.meta["method"] == "comparison") == compares] or [0])
            rid = secrets.token_hex(6)
            folder = os.path.join(self.data, rid)
            os.makedirs(folder)
            write_json(os.path.join(folder, "setup.json"), setup)
            run = Run(folder, dict(id=rid, owner=owner, number=number, state="queued", created=time.time(), reason=None,
                                   name=name, task=setup["task"], method=setup["method"]))
            run.save()
            self.runs[rid] = run
            self._start_waiting()
        return run

    def get(self, rid: str) -> Run:
        with self.lock:
            run = self.runs.get(rid)
        if run is None:
            raise RunError("This run does not exist. It may have been deleted.", 404)
        return run

    def _own(self, rid: str, client: str) -> Run:
        run = self.get(rid)
        if not client or run.meta["owner"] != _owner(client):
            raise RunError("Only the person who started this run can change it", 403)
        return run

    def stop(self, rid: str, client: str) -> Run:
        with self.lock:
            run = self._own(rid, client)
            if run.state == "queued":
                self._finish(run, "stopped", "stopped")
            elif run.state == "running":
                open(os.path.join(run.folder, "stop"), "w").close()  # the worker saves and leaves
        return run

    def delete(self, rid: str, client: str) -> None:
        with self.lock:
            run = self._own(rid, client)
            del self.runs[rid]
        self._kill(run)
        shutil.rmtree(run.folder, ignore_errors=True)

    def mine(self, client: str) -> List[Run]:
        owner = _owner(client)
        with self.lock:
            runs = [r for r in self.runs.values() if r.meta["owner"] == owner]
        return sorted(runs, key=lambda r: -r.meta["created"])

    def describe(self, run: Run, client: str) -> Dict[str, Any]:
        d = {k: run.meta.get(k) for k in ("id", "name", "number", "task", "method", "state", "reason", "created", "seconds")}
        d["setup"] = run.setup
        d["mine"] = bool(client) and run.meta["owner"] == _owner(client)
        if run.state == "queued":
            with self.lock:
                d["ahead"] = sum(r.state == "queued" and r.meta["created"] < run.meta["created"] for r in self.runs.values())
        return d

    # -- processes ---------------------------------------------------------------------------
    def _load(self) -> None:
        for rid in os.listdir(self.data):
            folder = os.path.join(self.data, rid)
            try:
                with open(os.path.join(folder, "run.json")) as f:
                    run = Run(folder, json.load(f))
            except (OSError, ValueError):
                continue
            if run.state == "running":  # its server is gone
                run.meta.update(state="stopped", reason="server stopped")
                run.save()
            self.runs[run.id] = run

    def _start_waiting(self) -> None:
        with self.lock:
            free = self.max_runs - sum(r.state == "running" for r in self.runs.values())
            waiting = sorted((r for r in self.runs.values() if r.state == "queued"), key=lambda r: r.meta["created"])
            for run in waiting[:max(0, free)]:
                root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                env = dict(os.environ, OMP_NUM_THREADS="1",
                           PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
                with open(os.path.join(run.folder, "worker.log"), "ab") as log:
                    run.process = subprocess.Popen(
                        [sys.executable, "-m", "pybotevolver.web.worker", run.folder, "--workers", str(self.workers),
                         "--max-minutes", str(self.max_minutes)],
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env,
                        start_new_session=True)  # its own process group, so that _kill reaches its children
                run.meta.update(state="running", started=time.time())
                run.save()

    def _finish(self, run: Run, state: str, reason: Optional[str], seconds: Optional[float] = None) -> None:
        run.meta.update(state=state, reason=reason, seconds=seconds)
        run.save()

    def poll(self) -> None:
        """Record the runs that have ended and start the ones that were waiting for them."""
        with self.lock:
            for run in list(self.runs.values()):
                if run.state != "running" or run.process is None or run.process.poll() is None:
                    continue
                try:
                    with open(os.path.join(run.folder, "result.json")) as f:
                        r = json.load(f)
                except (OSError, ValueError):
                    r = dict(state="failed", reason="The training process ended unexpectedly", seconds=None)
                self._finish(run, r["state"], r["reason"], r["seconds"])
            self._start_waiting()

    def _watch(self) -> None:
        while not self.closing.wait(0.3):
            self.poll()

    @staticmethod
    def _kill(run: Run) -> None:
        p = run.process
        if p is not None and p.poll() is None:
            if hasattr(os, "killpg"):
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
            p.wait()

    def close(self) -> None:
        self.closing.set()
        self.thread.join()
        with self.lock:
            for run in self.runs.values():
                if run.state == "running":
                    self._kill(run)
                    self._finish(run, "stopped", "server stopped")
