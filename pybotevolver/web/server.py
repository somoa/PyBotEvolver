"""HTTP server of the web app. Standard library only.

    GET    /                          the page (and /static/...)
    GET    /api/catalogue             tasks, methods and their settings
    POST   /api/preview               {setup, seed}: one trial of an untrained controller
    GET    /api/runs                  the visitor's runs
    POST   /api/runs                  {setup, name}: start training
    GET    /api/runs/ID?since=N       state and progress rows from N on
    POST   /api/runs/ID/stop
    DELETE /api/runs/ID
    GET    /api/runs/ID/replay?checkpoint=K&seed=S&robots=N&cell=C,R&stopped=A&blind=B
    GET    /api/runs/ID/test?checkpoint=K&robots=N&cell=C,R&stopped=A&blind=B
                                      A robots break down and B lose their sensors halfway
    GET    /api/runs/ID/map?checkpoint=K   behaviour map of an evolution
    GET    /api/runs/ID/network?checkpoint=K&cell=C,R   neurons and connections grown by NEAT
    GET    /api/runs/ID/experiment    the run as an experiment file
    POST   /api/comparisons           {ids, runs, same}: train the setups of some runs many times and compare them
    GET    /api/runs/ID/report        the report of a comparison, a web page
    GET    /api/runs/ID/files         its report, charts and tables, zipped

A visitor is whoever sends the same ``X-Visitor`` header, a random string the page keeps in
the browser. It decides whose runs are listed and who can stop or delete them. Anyone with
the address of a run can watch it.
"""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
import mimetypes
import os
import re
import threading
import traceback
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import replay
from .runs import ACTIVE, COMPARISON_RUNS, RunError, RunManager
from .tasks import build_config, catalogue, clean_setup

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MAX_BODY = 20_000
MAX_SEED = 2 ** 31


def rl_available() -> bool:
    return importlib.util.find_spec("torch") is not None


class App:
    """Answers API requests; knows nothing about HTTP."""

    def __init__(self, manager: RunManager):
        self.runs = manager
        self.cache = replay.Cache()
        self.maps = replay.Cache(16)
        self.rl = rl_available()

    def warm_up(self) -> None:
        """Compile (or load) the kernels, so the first visitor does not wait for them."""
        for t in catalogue()["tasks"]:
            for r in t["params"]:
                self.preview(dict(task=t["id"], robot=r), 1)

    # each returns something to send as JSON
    def catalogue(self):
        return dict(catalogue(), rl=self.rl, max_minutes=self.runs.max_minutes, comparison_runs=COMPARISON_RUNS, layouts=replay.TEST_LAYOUTS)

    def preview(self, data, seed):
        try:
            setup = clean_setup(data)
        except ValueError as e:
            raise RunError(str(e))
        key = ("preview", json.dumps([setup["task"], setup["robot"], setup["world"], setup["shared"]], sort_keys=True), seed)
        return self.cache.get(key, lambda: replay.record(*replay.untrained(setup), seed, setup))

    def create(self, client, data):
        if isinstance(data, dict) and data.get("method") == "rl" and not self.rl:
            raise RunError("Deep RL needs PyTorch on the server: pip install torch")
        return self.runs.describe(self.runs.create(client, data), client)

    def mine(self, client):
        out = []
        for r in self.runs.mine(client):
            rows = r.progress()
            out.append(dict(self.runs.describe(r, client), last=rows[-1] if rows else None))
        return out

    def run(self, rid, client, since):
        r = self.runs.get(rid)
        d = self.runs.describe(r, client)  # the state first: a finished run has all its rows
        return dict(d, since=since, rows=r.progress(since))

    def compare(self, client, ids, runs, same):
        return self.runs.describe(self.runs.compare(client, ids, runs, same), client)

    def _results(self, rid):
        r = self.runs.get(rid)
        path = os.path.join(r.folder, "report.html")
        if r.setup["method"] != "comparison" or r.state in ACTIVE or not os.path.exists(path):
            raise RunError("There is no report here yet", 404)
        return r

    def report(self, rid):
        with open(os.path.join(self._results(rid).folder, "report.html"), "rb") as f:
            return f.read()

    def files(self, rid):
        from ..comparison import load_comparison
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in load_comparison(self._results(rid).folder).files():
                z.write(p, f"comparison-{rid}/{os.path.basename(p)}")
        return out.getvalue()

    def _map(self, rid, checkpoint):
        r = self.runs.training(rid)
        return self.maps.get((rid, checkpoint), lambda: replay.behaviour_map(r.folder, r.setup, checkpoint))

    def map(self, rid, checkpoint):
        try:
            return replay.describe_map(self._map(rid, checkpoint))
        except (LookupError, FileNotFoundError) as e:
            raise RunError(str(e), 404)

    def _controller(self, rid, checkpoint, cell):
        r = self.runs.training(rid)
        setup = r.setup
        try:
            bmap = self._map(rid, checkpoint) if cell else None
            return setup, replay.checkpoint_config(r.folder, setup, checkpoint, bmap, cell)
        except (LookupError, FileNotFoundError) as e:
            raise RunError(str(e), 404)

    def replay(self, rid, checkpoint, seed, robots, cell=None, stopped=0, blind=0):
        self.runs.training(rid)

        def make():
            setup, (cfg, genome) = self._controller(rid, checkpoint, cell)
            return replay.record(cfg, genome, seed, setup, robots, stopped, blind)
        return self.cache.get(("replay", rid, checkpoint, seed, robots, cell, stopped, blind), make)

    def test(self, rid, checkpoint, robots, cell=None, stopped=0, blind=0):
        self.runs.training(rid)

        def make():
            _, (cfg, genome) = self._controller(rid, checkpoint, cell)
            return replay.test(cfg, genome, robots, stopped, blind)
        return self.cache.get(("test", rid, checkpoint, robots, cell, stopped, blind), make)

    def network(self, rid, checkpoint, cell=None):
        setup, (cfg, genome) = self._controller(rid, checkpoint, cell)
        try:
            return replay.networks(cfg, genome, setup)
        except LookupError as e:
            raise RunError(str(e), 404)

    def experiment(self, rid):
        return build_config(self.runs.training(rid).setup, output=f"runs/{rid}", workers=0).to_conf()


class Handler(BaseHTTPRequestHandler):
    app: App
    protocol_version = "HTTP/1.1"
    timeout = 60
    server_version, sys_version = "PyBotEvolver", ""

    def log_message(self, *a):
        pass

    # -- answers -----------------------------------------------------------------------------
    def _send(self, body: bytes, kind: str, status: int = 200, extra=()):
        zipped = len(body) > 1000 and "gzip" in self.headers.get("Accept-Encoding", "")
        if zipped:
            body = gzip.compress(body, 5)
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:")
        if zipped:
            self.send_header("Content-Encoding", "gzip")
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200):
        self._send(json.dumps(data, separators=(",", ":")).encode(), "application/json", status)

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
        except ValueError:
            n = -1
        if not 0 <= n <= MAX_BODY:
            self.close_connection = True
            raise RunError("Request too large", 413)
        raw = self.rfile.read(n)
        if not raw:
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            raise RunError("Expected JSON")
        if not isinstance(data, dict):
            raise RunError("Expected a JSON object")
        return data

    # -- requests ----------------------------------------------------------------------------
    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")

    def _handle(self, verb: str):
        try:
            url = urlsplit(self.path)
            body = self._body() if verb != "GET" else {}
            # browsers never send this header across sites without asking, so other pages cannot act here
            client = self.headers.get("X-Visitor", "")[:100]
            if verb != "GET" and not client:
                raise RunError("Missing visitor id", 403)
            if url.path.startswith("/api/"):
                self._api(verb, url.path[5:].rstrip("/"), parse_qs(url.query), body, client)
            elif verb == "GET":
                self._static(url.path)
            else:
                raise RunError("Not found", 404)
        except RunError as e:
            self._json(dict(error=str(e)), e.status)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception:
            traceback.print_exc()
            self._json(dict(error="Something went wrong on the server. Its log has the details."), 500)

    def _static(self, path: str):
        name = "index.html" if path == "/" else path[len("/static/"):] if path.startswith("/static/") else ""
        if name not in os.listdir(STATIC):
            raise RunError("Not found", 404)
        kind = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if name.endswith(".js"):
            kind = "text/javascript"
        with open(os.path.join(STATIC, name), "rb") as f:
            self._send(f.read(), kind + ("; charset=utf-8" if kind.startswith("text/") else ""))

    def _api(self, verb, path, query, body, client):
        def integer(key, default, lo, hi, where=None):
            v = (where or {}).get(key, default) if where is not None else query.get(key, [default])[0]
            if v is None:
                return None
            try:
                v = int(v)
            except (TypeError, ValueError):
                raise RunError(f"{key} must be a number")
            if not lo <= v <= hi:
                raise RunError(f"{key} must be between {lo} and {hi}")
            return v

        app = self.app
        if path == "catalogue" and verb == "GET":
            return self._json(app.catalogue())
        if path == "preview" and verb == "POST":
            return self._json(app.preview(body.get("setup"), integer("seed", 1, 0, MAX_SEED, body)))
        if path == "runs" and verb == "GET":
            return self._json(app.mine(client))
        if path == "runs" and verb == "POST":
            setup = body.get("setup")
            if not isinstance(setup, dict):
                raise RunError("Expected a setup")
            return self._json(app.create(client, dict(setup, name=body.get("name"))), 201)
        if path == "comparisons" and verb == "POST":
            return self._json(app.compare(client, body.get("ids"), body.get("runs"), body.get("same")), 201)
        m = re.fullmatch(r"runs/([0-9a-f]{12})(?:/(\w+))?", path)
        if m:
            rid, what = m.groups()
            if verb == "DELETE" and not what:
                app.runs.delete(rid, client)
                return self._json(dict(ok=True))
            if verb == "POST" and what == "stop":
                return self._json(app.runs.describe(app.runs.stop(rid, client), client))
            if verb == "GET":
                if not what:
                    return self._json(app.run(rid, client, integer("since", 0, 0, 10 ** 9)))
                if what == "report":
                    return self._send(app.report(rid), "text/html; charset=utf-8")
                if what == "files":
                    return self._send(app.files(rid), "application/zip",
                                      extra=[("Content-Disposition", f'attachment; filename="comparison-{rid}.zip"')])
                robots = integer("robots", None, 1, 40)
                failing = dict(stopped=integer("stopped", 0, 0, 40), blind=integer("blind", 0, 0, 40))
                cell = query.get("cell", [None])[0]
                if cell is not None:
                    if not re.fullmatch(r"\d{1,3},\d{1,3}", cell):
                        raise RunError("cell must be a column and a row, such as 3,7")
                    cell = tuple(int(x) for x in cell.split(","))
                if what == "map":
                    return self._json(app.map(rid, integer("checkpoint", 0, 0, 10 ** 6)))
                if what == "network":
                    return self._json(app.network(rid, integer("checkpoint", 0, 0, 10 ** 6), cell))
                if what == "replay":
                    return self._json(app.replay(rid, integer("checkpoint", 0, 0, 10 ** 6),
                                                 integer("seed", 1, 0, MAX_SEED), robots, cell, **failing))
                if what == "test":
                    return self._json(app.test(rid, integer("checkpoint", 0, 0, 10 ** 6), robots, cell, **failing))
                if what == "experiment":
                    return self._send(app.experiment(rid).encode(), "text/plain; charset=utf-8",
                                      extra=[("Content-Disposition", f'attachment; filename="swarm-{rid}.conf"')])
        raise RunError("Not found", 404)


def make_server(host: str = "127.0.0.1", port: int = 8000, **options) -> ThreadingHTTPServer:
    """A server ready to ``serve_forever``; ``options`` go to :class:`RunManager`. Its ``app``
    attribute is the :class:`App`."""
    manager = RunManager(**options)
    app = App(manager)
    try:
        server = ThreadingHTTPServer((host, port), type("AppHandler", (Handler,), {"app": app}))
    except OSError:
        manager.close()
        raise
    server.daemon_threads = True
    server.app = app
    return server


def serve(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = True, **options) -> None:
    import signal
    server = make_server(host, port, **options)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0", "::") else host
    url = f"http://{shown}:{server.server_address[1]}"
    print(f"PyBotEvolver Swarm Lab is running at {url}  (Ctrl+C to stop)", flush=True)
    if host in ("0.0.0.0", "::"):
        print("Other computers can reach it at this computer's network address.", flush=True)
    if not server.app.rl:
        print("Deep RL is off because PyTorch is not installed: pip install torch", flush=True)
    threading.Thread(target=server.app.warm_up, daemon=True).start()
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
        server.app.runs.close()
        server.server_close()
