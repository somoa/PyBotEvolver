"""The web app: its settings, its simulations and its server, with real (tiny) trainings."""
import json
import os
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
from pybotevolver.web.server import STATIC, make_server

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
PAIRS = [(t["id"], r) for t in tasks.TASKS for r in t["robots"]]


@pytest.mark.parametrize("task,robot", PAIRS)
@pytest.mark.parametrize("controllers", [1, 2])
def test_every_task_can_be_previewed(task, robot, controllers):
    seconds = 40 if robot == "kilobot" else 10
    setup = tasks.clean_setup(dict(task=task, robot=robot, world=dict(duration=seconds), shared=dict(controllers=controllers)))
    d = replay.record(*replay.untrained(setup), 1, setup)
    cells = d["frames"] * d["robots"]
    assert d["frames"] == 10 * seconds + 1 and len(d["pose"]) == cells * 3
    assert len(d["values"]) == cells * sum(s["n"] for s in d["sensors"])
    assert len(d["acts"]) == cells * sum(len(a["labels"]) for a in d["actions"])
    for part in d["sensors"] + d["actions"]:       # what the page needs to list and draw each part
        n = part.get("n", len(part["labels"]))
        assert len(part["labels"]) == len(part["signed"]) == n
        assert all(len(part[k]) == n for k in ("angles", "places", "beams") if k in part)
        assert len(part.get("elevations", [0])) == part.get("layers", 1)
    assert d["robot"] == robot                     # the 3D view has a model of each
    assert min(d["acts"]) >= -100 and max(d["acts"]) <= 100
    assert ("z" in d) == (robot == "crazyflie")
    if "z" in d:
        assert len(d["z"]) == cells and 0 <= min(d["z"]) and max(d["z"]) <= 1000 * d["ceiling"]
        assert len(d["prey_z"]) == d["frames"] * d["prey"]
    json.dumps(d, allow_nan=False)


@pytest.mark.parametrize("task,robot", PAIRS)
@pytest.mark.parametrize("method", ["evolution", "rl"])
@pytest.mark.parametrize("end", ["min", "max"])
def test_smallest_and_largest_settings_work(task, robot, method, end):
    t = tasks.task(task)
    world = {p["key"]: p[end] for p in tasks.params(t, tasks.robot(robot)) if p["type"] == "number"}
    setup = tasks.clean_setup(dict(task=task, robot=robot, method=method, world=world))
    make_simulator(tasks.build_config(setup), steps=1)


def test_robots_have_their_own_tasks_and_limits():
    with pytest.raises(ValueError):
        tasks.clean_setup(dict(task="light", robot="crazyflie"))
    with pytest.raises(ValueError):
        tasks.clean_setup(dict(task="light", robot="thymio2", world=dict(size=7)))
    assert tasks.clean_setup(dict(task="light"))["robot"] == "basic"
    conf = tasks.build_config(tasks.clean_setup(dict(task="spread", robot="thymio2")))
    assert conf["--robots"].classname() == "Thymio2Robot"
    setup = tasks.clean_setup(dict(task="cross", robot="crazyflie", world=dict(downwash=True, ranger=False)))
    conf = tasks.build_config(setup)
    assert conf["--robots"].bool("downwash") and "Ranger" not in conf.to_conf()


def test_navigation_scores_every_robot():
    setup = tasks.clean_setup(dict(task="cross", robot="crazyflie"))
    sim, ev = replay._simulator(*replay.untrained(setup), [1, 2], None)
    sim.run()
    each = ev.get_robot_fitness()
    assert each.shape == (2, 3) and np.allclose(each.mean(-1), ev.get_fitness()) and np.ptp(each) > 0


def test_guided_foraging_measures_height_in_3d():
    setup = tasks.clean_setup(dict(task="hover", robot="crazyflie", method="rl"))
    cfg = tasks.build_config(dict(setup, method="evolution", training=tasks.clean(tasks.METHODS[0]["params"], {})))
    sim = make_simulator(cfg, genome=replay.untrained(setup)[1])
    from pybotevolver.config import Args
    ev = create_evaluation(sim, Args("classname=GuidedForagingEvaluationFunction"))
    w, env = sim.world, sim.environment
    w.robot_pos[0], w.robot_z[0], w.carrying[0] = 0, [env.nest_height, env.nest_height + 1, 0.1], [0, 1, -1]
    ev.update(sim)
    assert ev.get_robot_fitness()[0] == pytest.approx([0.7, 0.2 + 0.5 * (1 - 1 / env.forage_limit), 0])


@pytest.mark.parametrize("bad", [
    None, dict(task="nope"), dict(task="light", method="nope"), dict(task="light", world=dict(robots=1000)),
    dict(task="light", world=dict(robots="5),plugins=(x")), dict(task="light", world=dict(goal="seek)")),
    dict(task="light", world=dict(see_robots=1)), dict(task="light", world=dict(speed=float("nan"))),
    dict(task="light", robot="nope"), dict(task="light", robot=[1]), dict(task="light", world=[1]), dict(task="light", shared=dict(controllers=True))])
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


@pytest.mark.parametrize("method,controllers,robot", [
    ("evolution", 1, "basic"), ("evolution", 2, "thymio2"), ("rl", 1, "epuck2"), ("rl", 2, "basic"),
    ("evolution", 1, "crazyflie"), ("rl", 1, "crazyflie"), ("rl", 1, "kilobot")])
def test_train_watch_and_test(client, method, controllers, robot):
    if method == "rl":
        pytest.importorskip("torch")
    task, seconds = dict(crazyflie=("hover", 10), kilobot=("light", 40)).get(robot, ("forage", 10))
    rid = client.train(dict(task=task, robot=robot, method=method, world=dict(duration=seconds, robots=4), training=TINY[method],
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
    d = client(f"/api/runs/{rid}/replay?checkpoint={ks[-1]}&stopped=1&blind=2")
    assert [x for x in d["stops"] if x is not None] == [seconds / 2] and sum(x is not None for x in d["blinds"]) == 2
    broken = client(f"/api/runs/{rid}/test?checkpoint={ks[-1]}&stopped=4")
    assert broken["layouts"] == 50 and client(f"/api/runs/{rid}/test?checkpoint={ks[-1]}") == t
    assert client.status(f"/api/runs/{rid}/test?checkpoint={ks[-1]}&stopped=-1") == 400
    assert client.status(f"/api/runs/{rid}/replay?checkpoint=999") == 404
    conf = parse_conf_string(client(f"/api/runs/{rid}/experiment", raw=True))
    assert conf["--robots"].int("numberofrobots") == 4


@pytest.mark.parametrize("selection", ["best", "tournament", "cma", "neat", "novelty", "map"])
def test_every_selection_gives_a_behaviour_map(client, selection):
    rid = client.train(dict(task="light", world=dict(duration=10, robots=2), training=dict(TINY["evolution"], selection=selection)))
    run = client.wait(rid, "done", "failed")
    assert run["state"] == "done", run["reason"]
    k = run["rows"][-1]["k"]
    m = client(f"/api/runs/{rid}/map?checkpoint={k}")
    assert m["bins"] == [10, 10] and m["cells"]
    x, y, score = m["cells"][-1]
    assert score <= m["cells"][0][2]
    at = f"checkpoint={k}&cell={x},{y}"
    assert client(f"/api/runs/{rid}/replay?{at}")["robots"] == 2
    assert client(f"/api/runs/{rid}/test?{at}")["layouts"] == 50
    empty = next(f"{i},{j}" for i in range(10) for j in range(10) if [i, j] not in [c[:2] for c in m["cells"]])
    assert client.status(f"/api/runs/{rid}/replay?checkpoint={k}&cell={empty}") == 404
    assert client.status(f"/api/runs/{rid}/replay?checkpoint={k}&cell=x") == 400
    assert client.status(f"/api/runs/{rid}/map?checkpoint=999") == 404
    assert client.status(f"/api/runs/{rid}/network?{at}") == (200 if selection == "neat" else 404)


@pytest.mark.parametrize("task,robot,controllers", [("forage", "basic", 2), ("light", "kilobot", 1), ("hover", "crazyflie", 1)])
def test_networks_grown_by_neat_can_be_drawn(client, task, robot, controllers):
    training = dict(population=20, generations=5, samples=1, selection="neat", growth=2)
    rid = client.train(dict(task=task, robot=robot, world=dict(duration=40 if robot == "kilobot" else 10), training=training,
                            shared=dict(controllers=controllers)))
    assert client.wait(rid, "done", "failed")["state"] == "done"
    nets = client(f"/api/runs/{rid}/network?checkpoint=4")["networks"]
    assert len(nets) == controllers
    for n in nets:
        assert n["links"] and all(max(a, b) < len(n["neurons"]) for a, b, _, _ in n["links"])
        assert all(0 <= x <= 1 and 0 <= y <= 1 for _, _, x, y in n["neurons"])
        assert sum(k == "hidden" for k, *_ in n["neurons"]) == n["hidden"]


def test_settings_that_depend_on_others():
    params = {p["key"]: p for p in tasks.method("evolution")["params"]}
    for p in params.values():
        for key, values in p.get("when", {}).items():
            assert set(values) <= {o["value"] for o in params[key]["options"]}
    assert set(tasks.POPULATIONS) == {o["value"] for o in params["selection"]["options"]}
    conf = tasks.build_config(tasks.clean_setup(dict(task="light", training=dict(selection="neat", growth=2, network="mlp"))))
    assert "GraphNetwork" in conf.to_conf() and conf["--population"].float("addneuron") == pytest.approx(0.2)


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


def test_repeat_and_compare(client, server):
    pytest.importorskip("torch")
    import io
    import zipfile
    ids = []
    for method in ("evolution", "rl"):
        ids.append(client.train(dict(task="light", method=method, world=dict(duration=10, robots=2), training=TINY[method])))
        assert client.wait(ids[-1], "done", "failed")["state"] == "done"
    ask = dict(ids=ids, runs=5, same=False)
    for bad in (dict(ids=ids[:1]), dict(ids=[ids[0]] * 2), dict(ids="x"), dict(runs=1000), dict(runs=[5]), dict(same=1), dict(ids=[1, 2])):
        assert client.status("/api/comparisons", "POST", dict(ask, **bad)) == 400
    cid = client("/api/comparisons", "POST", ask)["id"]
    assert client.status(f"/api/runs/{cid}/report", raw=True) == 404                  # not ready
    r = client.wait(cid, "done", "failed", seconds=200)
    assert r["state"] == "done", r["reason"]
    assert [x["k"] for x in r["rows"]] == list(range(1, 11))
    page = client(f"/api/runs/{cid}/report", raw=True)
    assert "Evolution (run 1)" in page and "Deep RL (run 2)" in page
    with urllib.request.urlopen(f"{client.base}/api/runs/{cid}/files") as f:
        assert any(n.endswith("runs.csv") for n in zipfile.ZipFile(io.BytesIO(f.read())).namelist())
    for what in ("replay?checkpoint=0", "test?checkpoint=0", "map", "experiment", "network"):
        assert client.status(f"/api/runs/{cid}/{what}", raw=True) == 404
    assert client.status("/api/comparisons", "POST", dict(ask, ids=[ids[0], cid])) == 404
    assert client.status(f"/api/runs/{ids[0]}/report", raw=True) == 404
    second = client("/api/comparisons", "POST", ask)["id"]                             # stopped before a run ends
    client(f"/api/runs/{second}/stop", "POST")
    assert client.wait(second, "stopped", "failed")["state"] == "stopped"


def test_3d_view_has_a_model_of_every_robot():
    with open(os.path.join(STATIC, "arena3d.js"), encoding="utf-8") as f:
        code = f.read()
    assert all(f"\n  {r['id']}(r, body, m) {{" in code for r in tasks.ROBOTS)


def test_page_and_bad_requests(client, server):
    assert "Swarm Lab" in client("/", raw=True)
    for name in ("app.js", "arena3d.js", "three.js"):
        assert client.status(f"/static/{name}", raw=True) == 200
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
