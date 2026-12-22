"""The web app: its settings, its simulations and its server, with real (tiny) trainings."""
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from pybotevolver import make_simulator, parse_conf_string
from pybotevolver.evolution.evaluation import create_evaluation
from pybotevolver.sim import kernels
from pybotevolver.web import replay, tasks
from pybotevolver.web.server import make_server

TINY = dict(evolution=dict(population=10, generations=5, samples=1), rl=dict(experience=100, hidden=8))


# ------------------------------------------------------------------------------- library parts
def scored(robots, positions, evaluation, extra=""):
    cfg = parse_conf_string(f"""--robots classname=DifferentialDriveRobot, numberofrobots={robots}
        --controllers classname=DummyController
        --environment classname=ScatteredEnvironment, width=4, height=4, steps=1 {extra}
        --evaluation classname={evaluation}""")
    sim = make_simulator(cfg)
    ev = create_evaluation(sim, cfg["--evaluation"])
    sim.world.robot_pos[0] = positions
    ev.update(sim)
    return ev


def test_scattered_robots_depend_on_the_seed_only():
    cfg = parse_conf_string("""--robots classname=DifferentialDriveRobot, numberofrobots=6
        --controllers classname=DummyController
        --environment classname=ScatteredEnvironment, width=4, height=2, margin=0.3""")
    a, b = make_simulator(cfg, seeds=[1, 2, 1]), make_simulator(cfg, seeds=[1])
    assert np.array_equal(a.world.robot_pos[0], a.world.robot_pos[2])
    assert np.array_equal(a.world.robot_pos[0], b.world.robot_pos[0])
    assert not np.allclose(a.world.robot_pos[0], a.world.robot_pos[1])
    assert np.abs(a.world.robot_pos[..., 0]).max() <= 1.7 and np.abs(a.world.robot_pos[..., 1]).max() <= 0.7


def test_aggregation_is_one_when_touching_and_zero_when_far():
    assert scored(2, [[0, 0], [0.1, 0]], "AggregationEvaluationFunction").get_fitness()[0] == pytest.approx(1)
    assert scored(2, [[-1.5, 0], [1.5, 0]], "AggregationEvaluationFunction").get_fitness()[0] == 0


def test_coverage_counts_overlaps_once():
    apart = scored(2, [[-1, 0], [1, 0]], "CoverageEvaluationFunction, radius=0.6, cell=0.05").get_fitness()[0]
    together = scored(2, [[0, 0], [0, 0]], "CoverageEvaluationFunction, radius=0.6, cell=0.05").get_fitness()[0]
    assert apart == pytest.approx(1, abs=0.02) and together == pytest.approx(0.5, abs=0.02)


def test_compiled_kernels_match_numpy(monkeypatch):
    if not kernels.HAVE_NUMBA:
        pytest.skip("needs Numba")
    from pybotevolver.sim import collisions, sensors
    from pybotevolver.config import Args
    from pybotevolver.sim.world import World
    rng = np.random.default_rng(3)
    E, N = 40, 8
    walls = np.tile([[0, 2.0, 4, .1], [2.0, 0, .1, 4], [.5, .3, 1, .4], [-1, -.7, .2, 1.2]], (E, 1, 1))
    pos, active, on = rng.uniform(-2.1, 2.1, (E, N, 2)), rng.random((E, N)) > .1, rng.random((E, 4)) > .1

    def run():
        w = World(E, range(E))
        w.allocate_robots(N, .05)
        w.robot_pos[:], w.robot_ori[:], w.walls, w.wall_active = pos, pos[..., 0] * 3, walls, on
        s = sensors.WallRaySensor(w, None, 1, Args("range=1.5,numbersensors=4,numberofrays=5,cutoffangle=60"))
        s.update()
        cells = np.stack(np.meshgrid(np.linspace(-2, 2, 9), np.linspace(-2, 2, 9)), -1).reshape(-1, 2)
        return (*collisions._wall_resolve(pos.copy(), .05, walls, on, active), s.readings,
                kernels.nearest_cells(cells, pos, active, .6))

    fast = run()
    monkeypatch.setattr(collisions, "wall_resolve_nb", None)
    monkeypatch.setattr(sensors, "wall_rays_nb", None)
    monkeypatch.setattr(kernels, "HAVE_NUMBA", False)
    for a, b in zip(fast, run()):
        assert a.any() and np.allclose(a, b, atol=1e-12)


def test_guided_foraging_pays_only_for_deliveries():
    cfg = parse_conf_string("""--robots classname=DifferentialDriveRobot, numberofrobots=2
        --controllers classname=DummyController
        --environment classname=RoundForageEnvironment, numberofpreys=3, steps=9
        --evaluation classname=GuidedForagingEvaluationFunction""")
    sim = make_simulator(cfg)
    w, ev = sim.world, create_evaluation(sim, cfg["--evaluation"])
    w.robot_pos[0] = [[1.0, 0], [0.1, 0]]
    w.carrying[0] = [0, 1]
    ev.update(sim)
    assert ev.get_robot_fitness()[0] == pytest.approx([0.2 + 0.5 * 0.5, 0.2 + 0.5 * 0.95])
    w.carrying[0] = -1                 # robot 0 drops its prey outside, robot 1 in the nest
    w.stats["foraged"][:] = 1
    ev.update(sim)
    assert ev.get_robot_fitness()[0] == pytest.approx([0, 1])


# ------------------------------------------------------------------------------- settings
@pytest.mark.parametrize("task", [t["id"] for t in tasks.TASKS])
@pytest.mark.parametrize("controllers", [1, 2])
def test_every_task_can_be_previewed(task, controllers):
    setup = tasks.clean_setup(dict(task=task, world=dict(duration=10), shared=dict(controllers=controllers)))
    d = replay.record(*replay.untrained(setup), 1, setup)
    assert d["frames"] == 101 and len(d["pose"]) == 101 * d["robots"] * 3
    assert len(d["values"]) == 101 * d["robots"] * sum(s["n"] for s in d["sensors"])
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("bad", [
    None, dict(task="nope"), dict(task="light", method="nope"), dict(task="light", world=dict(robots=1000)),
    dict(task="light", world=dict(robots="5),plugins=(x")), dict(task="light", world=dict(goal="seek)")),
    dict(task="light", world=dict(see_robots=1)), dict(task="light", world=dict(speed=float("nan"))),
    dict(task="light", world=[1]), dict(task="light", shared=dict(controllers=True))])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        tasks.clean_setup(bad)


def test_unknown_settings_never_reach_the_experiment():
    setup = tasks.clean_setup({"task": "light", "world": {"plugins": "evil.py"}, "--plugins": "evil.py"})
    assert "evil" not in tasks.build_config(setup).to_conf()


# ------------------------------------------------------------------------------- server
class Client:
    def __init__(self, port, visitor):
        self.base, self.visitor = f"http://127.0.0.1:{port}", visitor

    def __call__(self, path, method="GET", body=None, raw=False):
        req = urllib.request.Request(self.base + path, method=method, headers={"X-Visitor": self.visitor} if self.visitor else {},
                                     data=json.dumps(body).encode() if body is not None else None)
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.read().decode() if raw else json.loads(r.read())

    def status(self, *a, **k):
        try:
            self(*a, **k)
            return 200
        except urllib.error.HTTPError as e:
            return e.code

    def train(self, setup):
        return self("/api/runs", "POST", dict(setup=setup))["id"]

    def wait(self, rid, *states, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            r = self(f"/api/runs/{rid}")
            if r["state"] in states:
                return r
            time.sleep(0.1)
        raise AssertionError(f"still {r['state']}: {r}")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    s = make_server(port=0, data=str(tmp_path_factory.mktemp("web runs")), max_runs=1, workers=1, per_visitor=2)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.shutdown()
    s.app.runs.close()
    s.server_close()


@pytest.fixture
def client(server, request):
    return Client(server.server_address[1], request.node.name)


@pytest.mark.parametrize("method,controllers", [("evolution", 1), ("evolution", 2), ("rl", 1), ("rl", 2)])
def test_train_watch_and_test(client, method, controllers):
    if method == "rl":
        pytest.importorskip("torch")
    rid = client.train(dict(task="forage", method=method, world=dict(duration=10, robots=4), training=TINY[method],
                            shared=dict(controllers=controllers)))
    run = client.wait(rid, "done", "failed")
    assert run["state"] == "done", run["reason"]
    ks = [r["k"] for r in run["rows"]]
    assert ks == list(range(len(ks))) and len(ks) >= 2
    assert client(f"/api/runs/{rid}?since=1")["rows"] == run["rows"][1:]
    for k in (ks[0], ks[-1]):
        d = client(f"/api/runs/{rid}/replay?checkpoint={k}&seed=5&robots=7")
        assert d["robots"] == 7
    t = client(f"/api/runs/{rid}/test?checkpoint={ks[-1]}")
    assert t["layouts"] == 50 and t["low"] <= t["mean"] <= t["high"]
    assert client.status(f"/api/runs/{rid}/replay?checkpoint=999") == 404
    conf = parse_conf_string(client(f"/api/runs/{rid}/experiment", raw=True))
    assert conf["--robots"].int("numberofrobots") == 4


def test_queue_stop_and_ownership(client, server):
    long = dict(task="gather", training=dict(population=200, generations=200))
    first, second = client.train(long), client.train(long)
    client.wait(first, "running")
    assert client(f"/api/runs/{second}")["state"] == "queued"
    assert client.status("/api/runs", "POST", dict(setup=long)) == 429            # two is the limit here
    other = Client(server.server_address[1], "somebody else")
    assert other("/api/runs") == [] and other(f"/api/runs/{first}")["mine"] is False
    assert other.status(f"/api/runs/{first}/stop", "POST") == 403
    assert other.status(f"/api/runs/{first}", "DELETE") == 403
    while not client(f"/api/runs/{first}")["rows"]:
        time.sleep(0.1)
    client(f"/api/runs/{first}/stop", "POST")
    run = client.wait(first, "stopped")
    assert client.status(f"/api/runs/{first}/replay?checkpoint={run['rows'][-1]['k']}") == 200
    client.wait(second, "running")
    folder = server.app.runs.get(second).folder
    process = server.app.runs.get(second).process
    client(f"/api/runs/{second}", "DELETE")                                      # while it trains
    assert process.poll() is not None and client.status(f"/api/runs/{second}") == 404
    import os
    assert not os.path.exists(folder)


def test_page_and_bad_requests(client, server):
    assert "Swarm Lab" in client("/", raw=True)
    assert client.status("/static/app.js", raw=True) == 200
    for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/etc/passwd", "/api/runs/zz", "/api/nope"):
        assert client.status(path) == 404
    assert client.status("/api/runs", "POST", dict(setup=dict(task="nope"))) == 400
    assert client.status("/api/runs", "POST", dict(setup="x" * 30000)) == 413
    assert client.status("/api/preview", "POST", dict(setup=dict(task="light"), seed=-1)) == 400
    assert Client(server.server_address[1], "").status("/api/runs", "POST", dict(setup=dict(task="light"))) == 403


def test_runs_survive_a_restart(tmp_path):
    from pybotevolver.web.runs import RunManager
    m = RunManager(str(tmp_path), workers=1)
    run = m.create("me", dict(task="gather", training=dict(population=200, generations=200)))
    m.close()
    again = RunManager(str(tmp_path), workers=1)
    assert [(r.id, r.state) for r in again.mine("me")] == [(run.id, "stopped")]
    again.close()
