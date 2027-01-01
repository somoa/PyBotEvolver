"""The Swarm Studio: the functions of its notebooks, the tools that write code, the files, the process that runs
code and the server."""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string
from pybotevolver.studio import (api, by_hand, coach, curves, evaluate, files, hints, lab, library, links, tools, train, watch, with_fitness,
                                  with_sensor)
from pybotevolver.studio.server import KernelProcess, make_server
from pybotevolver.web import tasks

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


def experiment(task="light", method="evolution", world=None, shared=None, **training):
    training = training or dict(population=10, generations=5, samples=1) if method == "evolution" else dict(experience=100, hidden=8)
    return tasks.build_config(tasks.clean_setup(dict(task=task, method=method, world=world, shared=shared, training=training)))


# ------------------------------------------------------------------------------- functions of the notebooks
@pytest.mark.parametrize("name", ["walls", "aggregation", "predator_prey", "kilobot", "epuck2_light", "crazyflie", "aerial_forage",
                                  "heterogeneous_rl", "collective_transport", "phototaxis_rl"])
def test_any_experiment_can_be_watched(name):
    cfg = load_config(os.path.join(EXAMPLES, name + ".conf"))
    cfg["--environment"].set("steps", 40)
    r = watch(cfg)
    d = r.data()
    frames, robots = d["frames"], d["robots"]
    assert len(d["pose"]) == 3 * frames * robots and len(d["groups"]) == robots
    assert len(d["values"]) == frames * robots * sum(s["n"] for s in d["sensors"])
    assert len(d["acts"]) == frames * robots * sum(len(a["labels"]) for a in d["actions"])
    assert r.paths.shape == (frames, robots, 2)
    if not d["open"]:
        assert np.abs(r.paths).max() <= d["size"] / 2 + 0.01
    json.dumps(d, allow_nan=False)
    assert (len(set(d["groups"])) == 2) == (name in ("predator_prey", "heterogeneous_rl"))


def test_a_program_drives_the_robots():
    cfg = experiment()

    def follow(me):
        light = me.sense("light")
        if light.front and light.front == light.strongest:
            me.wheels(1, 1)
        elif light.left > light.right:
            me.wheels(-0.3, 0.3)
        else:
            me.wheels(0.3, -0.3)

    good, still = evaluate(by_hand(cfg, follow), episodes=10), evaluate(by_hand(cfg, lambda me: None), episodes=10)
    assert good.mean > 0.4 > 0.05 > abs(still.mean)
    paths = watch(by_hand(cfg, lambda me: None)).paths
    assert np.allclose(paths[0], paths[-1], atol=0.02)


def test_a_program_has_memory_and_directions():
    seen = []

    def spin(me):
        me.memory["steps"] = me.memory.get("steps", 0) + 1
        seen.append((me.number, me.memory["steps"], round(me.time, 3)))
        me.wheels(-1, 1)

    cfg = experiment(world=dict(robots=2, duration=10))
    watch(by_hand(cfg, spin))
    assert seen[-1] == (1, 100, 9.9) and {n for n, _, _ in seen} == {0, 1}
    r = lab.Reading([0.1, 0.7, 0.2, 0.4], [0, 90, 180, -90])
    assert (r.front, r.left, r.back, r.right, r.strongest) == (0.1, 0.7, 0.2, 0.4, 0.7)
    with pytest.raises(ValueError, match="light, robots"):
        watch(by_hand(cfg, lambda me: me.sense("food")))
    with pytest.raises(ValueError, match="no KilobotMotorActuator"):
        watch(by_hand(cfg, lambda me: me.motors(1, 1)))
    with pytest.raises(ValueError, match="nothing to train"):
        train(by_hand(cfg, spin))


def test_own_fitness_and_sensor():
    cfg = experiment(world=dict(robots=3))
    ones = with_fitness(cfg, lambda w: np.ones((w.num_envs, w.num_robots)))
    assert evaluate(ones, episodes=4).scores == pytest.approx(np.ones(4))
    assert cfg["--evaluation"].classname() == "PhototaxisEvaluationFunction"      # the original stays

    def clock(w):
        return np.full((w.num_envs, w.num_robots), w.time / w.steps)
    d = watch(with_sensor(cfg, clock)).data()
    values = np.array(d["values"]).reshape(d["frames"], d["robots"], -1)[:, 0, -1]
    assert d["sensors"][-1]["name"].startswith("clock") and values[0] == 0 and values[-1] > 95

    def clock(w):                                 # noqa: F811  another function with the same name
        return np.zeros((w.num_envs, w.num_robots))
    first, second = with_fitness(cfg, clock), with_fitness(cfg, lambda w: 0)
    assert evaluate(first, episodes=2).mean == 0
    with pytest.raises(ValueError, match="one number per robot"):
        watch(second)
    groups = with_fitness(experiment(method="rl", shared=dict(controllers=2)), clock)["--controllers"].sub("groups")
    assert {groups.sub(g).sub("reward").classname() for g in groups} == {first["--evaluation"].classname()} or \
        all(groups.sub(g).sub("reward").classname().startswith("clock") for g in groups)
    assert groups.sub("a").sub("reward").float("scale") == 30


def test_training_gives_the_same_result_with_and_without_pictures():
    cfg = with_fitness(experiment(), lambda w: 1 - np.linalg.norm(w.robot_pos - w.light_pos[:, :1], axis=-1) / 6)
    a, b = train(cfg, "a"), train(cfg, "b", live=False)
    assert np.array_equal(a.best_genome, b.best_genome) and a.score == b.score
    assert len(a.history) == 5 and a.state == "done" and a.data()["replay"] and not b.data()["replay"]
    assert evaluate(a, episodes=5).scores.shape == (5,)
    assert [s["name"] for s in curves(a, b).data()["series"]] == ["a", "b"]
    assert list(curves({"x": a}).trainings) == ["x"]
    with pytest.raises(ValueError, match="one to 3"):
        curves(a, a, a, a)
    pytest.importorskip("matplotlib")
    for r in (a, watch(a), evaluate(a, episodes=5)):
        assert r._repr_png_().startswith(b"\x89PNG")


def test_deep_rl(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.chdir(tmp_path)
    r = train(experiment(method="rl", world=dict(duration=10)))
    assert r.state == "done" and r.history and os.path.exists(os.path.join(r.folder, "_policy.conf"))
    assert evaluate(r, episodes=5).scores.shape == (5,) and watch(r).title == "Deep RL"


# ------------------------------------------------------------------------------- tools
def test_experiments_survive_being_written_as_text():
    k = 0
    for t in tasks.TASKS:
        for robot in t["robots"]:
            for method, selection in [("evolution", s) for s in tasks.POPULATIONS] + [("rl", None)]:
                k += 1
                setup = tasks.clean_setup(dict(task=t["id"], robot=robot, method=method, shared=dict(controllers=1 + k % 2),
                                               training=dict(selection=selection) if selection else {}))
                space = {}
                exec(tools.write("experiment", dict(name="x", setup=setup))["code"], space)
                wanted = tasks.build_config(setup).to_dict()
                for key in ["executor", "evolution"] + ([] if selection in ("novelty", "map") else ["behaviour"]):
                    wanted.pop(key, None)
                assert space["x"].to_dict() == wanted


def variants(t):
    """The default values of a tool, and each other option of its choices."""
    out = [{}]
    for f in t["fields"]:
        if f["type"] == "choice":
            out += [{f["key"]: o["value"], **({k: v[0] for k, v in f.get("when", {}).items()})} for o in f["options"]]
    return out


@pytest.mark.parametrize("tool", [t["id"] for t in tools.TOOLS if t["id"] not in ("experiment", "sweep")])
def test_the_code_of_every_tool_runs(tool, monkeypatch):
    if tool in ("curves", "chart"):
        pytest.importorskip("matplotlib").use("Agg")
    small = dict(robots=3, duration=10)
    light, forage = experiment(world=small), experiment("forage", world=small)
    thymio = tasks.build_config(tasks.clean_setup(dict(task="light", robot="thymio2")))
    kilobot = tasks.build_config(tasks.clean_setup(dict(task="light", robot="kilobot", world=dict(robots=3, duration=40))))
    walls = tasks.build_config(tasks.clean_setup(dict(task="spread", world=small)))
    crazyflie = tasks.build_config(tasks.clean_setup(dict(task="cross", robot="crazyflie")))
    results = {id(c): train(c, live=False) for c in (light, forage)} if tool in ("evaluate", "curves", "chart") else {}
    for values in variants(tools.tool(tool)):
        needs = set(values.values())
        cfg = (forage if needs & {"food", "nest", "forage"} else kilobot if "kilobot" in needs else walls if "walls" in needs
               else light if needs & {"robots", "new"} else crazyflie if "fly" in needs else kilobot if "motors" in needs else thymio if needs & {"infrared", "avoid"} else light)
        written = tools.write(tool, values)
        space = dict(experiment=cfg, result=results.get(id(cfg)), result2=results.get(id(light)))
        exec(written["code"], space)
        for name, kind in written["makes"].items():
            assert name in space, written["code"]
            if kind == "experiment":
                watch(space[name])


def offered(t, has):
    """The values that the form of a tool can have for an experiment with these abilities, one choice at a time."""
    usable = {f["key"]: [o["value"] for o in f["options"] if tools.fits(o.get("needs", []), has)] for f in t["fields"] if f["type"] == "choice"}
    base = {f["key"]: usable[f["key"]][0] for f in t["fields"] if f["type"] == "choice" and f["default"] not in usable[f["key"]] and usable[f["key"]]}
    base.update({f["key"]: 1 if tools.fits(f.get("needs", []), has) else 0 for f in t["fields"] if f["type"] == "number" and t["id"] == "fitness"})
    out = [base]
    for f in t["fields"]:
        for value in usable.get(f["key"], []):
            when = {k: next((x for x in v if x in usable[k]), None) for k, v in f.get("when", {}).items()}
            if None not in when.values():
                out.append({**base, **when, f["key"]: value})
    return out


@pytest.mark.parametrize("task, robot", [(t["id"], r) for t in tasks.TASKS for r in t["robots"]])
def test_what_the_forms_offer_works_with_every_experiment(task, robot):
    """Starter code must run with the experiment that it is for, whatever is chosen in the form."""
    pytest.importorskip("matplotlib").use("Agg")
    from types import SimpleNamespace
    import matplotlib.pyplot as plt
    cfg = tasks.build_config(tasks.clean_setup(dict(task=task, robot=robot, world=dict(robots=3))))
    cfg["--environment"].set("steps", 30)
    has = lab.abilities(cfg)
    assert "evolution" in has
    genome = np.zeros(make_simulator(cfg, seed=1).genome_length)
    for tool in ("fitness", "sensor", "program", "chart"):
        for values in offered(tools.tool(tool), has):
            if tool == "chart" and values.get("kind") != "time":
                continue
            written = tools.write(tool, values)
            space = dict(experiment=cfg, result=SimpleNamespace(experiment=cfg, best_genome=genome))
            exec(written["code"], space)
            for name, kind in written["makes"].items():
                if kind == "experiment":
                    watch(space[name])
            plt.close("all")


def test_what_an_experiment_has():
    has = lab.abilities(experiment())
    assert {"light", "robots", "wheels", "a light", "evolution"} <= set(has) and not {"infrared", "walls", "a nest", "deliveries"} & set(has)
    assert "evolution" not in lab.abilities(experiment(method="rl"))
    assert {"food", "nest", "carrying", "pick", "some food", "deliveries"} <= set(lab.abilities(experiment("forage")))
    assert tools.fits(["wheels", "light|food", "!walls"], has) and not tools.fits(["!light"], has) and not tools.fits(["walls|food"], has)
    assert tools.write("experiment", {})["has"] == lab.abilities(tasks.build_config(tasks.clean_setup(dict(task="light"))))


def test_robots_turn_away_from_walls_with_the_added_sensor():
    space = dict(experiment=experiment(world=dict(robots=3, duration=60)))
    exec(tools.write("program", dict(behaviour="avoid"))["code"], space)
    half = space["experiment"]["--environment"].float("width") / 2
    paths = watch(space["programmed"]).paths
    assert np.linalg.norm(np.diff(paths, axis=0), axis=-1).sum(axis=0).min() > half      # they keep driving
    assert (np.abs(paths) > half - 0.15).any(axis=-1).mean() < 0.05                       # but rarely along a wall


def test_sweep():
    pytest.importorskip("matplotlib").use("Agg")
    space = dict(experiment=experiment(world=dict(duration=10)))
    exec(tools.write("sweep", dict(values="2, 4"))["code"], space)
    assert list(space["by_value"]) == [2, 4]
    for setting in tools.SWEEPS:
        compile(tools.write("sweep", dict(setting=setting))["code"], setting, "exec")


@pytest.mark.parametrize("tool, values", [
    ("train", dict(name="x; import os")), ("train", dict(what="f()")), ("train", dict(name="class")), ("sweep", dict(values="1, x")),
    ("sweep", dict(values="0.5")), ("watch", dict(robots=99)), ("nothing", {}), ("train", []), ("experiment", dict(setup=dict(task="x"))),
    ("curves", dict(first="a", second="a"))])
def test_tools_refuse_bad_settings(tool, values):
    with pytest.raises(ValueError):
        tools.write(tool, values)


def test_labels_cannot_become_code():
    code = tools.write("train", dict(label="a'); print('oops"))["code"]
    seen = []
    exec(code.replace("from pybotevolver.studio import train", ""), dict(train=lambda e, name: seen.append(name), experiment=None))
    assert seen == ["a'); print('oops"]


# ------------------------------------------------------------------------------- help
ENTRIES = {x["name"]: x for section in api.SECTIONS for x in section["items"]}


def test_the_help_lists_everything():
    import pybotevolver.studio as studio
    public = {n for n in studio.__all__}
    assert public <= set(ENTRIES)
    for c, prefix in ((lab.Me, "me."), (lab.Reading, "reading.")):
        for name in vars(c):
            assert name.startswith("_") or prefix + name in ENTRIES, name
    world = make_simulator(experiment(), seed=1).world
    for name in ENTRIES:
        if name.startswith("world."):
            assert hasattr(world, name[6:]), name
    c = api.catalogue()
    assert json.dumps(c) and all(b["items"] for b in c["blocks"])
    assert "WallRaySensor" in {x["name"] for x in c["blocks"][0]["items"]} and not any("ProgramC" in x["name"] for b in c["blocks"] for x in b["items"])


def test_every_example_of_the_help_runs(monkeypatch):
    import textwrap
    pytest.importorskip("matplotlib").use("Agg")
    small = dict(robots=3, duration=10)
    cfgs = [experiment(world=small), experiment("forage", world=small)] + [
        tasks.build_config(tasks.clean_setup(dict(task=t, robot=r))) for t, r in (("light", "kilobot"), ("spread", "kilobot"), ("cross", "crazyflie"))]
    for cfg in cfgs:
        cfg["--environment"].set("steps", 80)
    cfgs = [(cfg, lab.abilities(cfg)) for cfg in cfgs]
    a, b = train(cfgs[0][0], live=False), train(cfgs[0][0], live=False)
    for name, x in ENTRIES.items():
        if not x["example"]:
            continue
        cfg = next((c for c, has in cfgs if tools.fits(x["needs"], has)), None)
        if cfg is None:
            assert name == "me.say"               # no task of the Swarm Lab talks
            continue
        space = dict(experiment=cfg, result=a, result2=b, np=np)
        if name.startswith("me."):
            exec("def robot(me):\n" + textwrap.indent(x["example"], "    "), space)
            watch(by_hand(cfg, space["robot"]))
        elif name.startswith("world."):
            var = x["example"].split(" = ")[0]
            exec(f"def score(world):\n    {x['example']}\n    return np.zeros((world.num_envs, world.num_robots)) + (0 * np.sum({var}))", space)
            watch(with_fitness(cfg, space["score"]))
        else:
            exec(x["example"], space)
            for made in ("scored", "seeing"):
                if made in space:
                    watch(space[made])


def fixes(source, **space):
    """The hints for a cell that fails."""
    try:
        exec(compile(source, "cell", "exec"), space)
    except Exception as e:
        import traceback
        line = [f.lineno for f in traceback.extract_tb(e.__traceback__) if f.filename == "cell"][-1]
        return hints.suggest(e, source, line, space)
    raise AssertionError("It did not fail")


def test_hints_for_a_missing_sensor():
    written = tools.write("program", dict(behaviour="avoid", obstacles="infrared"))["code"]
    cfg = experiment(world=dict(robots=3, duration=10))
    found = fixes(written, experiment=cfg)
    assert "sees the walls" in found[0]["text"] and 'sensor "robots"' in found[1]["text"] and len(found) == 3
    for x in found[:2]:                           # the changed cell works
        exec(x["code"], dict(experiment=cfg))
    assert 'me.sense("light")' in fixes(written.replace("infrared", "ligth"), experiment=cfg)[0]["code"]


def test_other_hints():
    cfg = experiment(world=dict(robots=3, duration=10))
    assert fixes("x = np.zeros(3)")[0]["code"] == "import numpy as np\n\nx = np.zeros(3)"
    code = fixes("from pybotevolver.studio import train\n\nwatch(experiment)", experiment=cfg)[0]["code"]
    assert code.startswith("from pybotevolver.studio import train, watch\n")
    assert fixes("y = numbr + 1", number=1)[0]["code"] == "y = number + 1"
    assert fixes("cfg = experiment.cpoy()", experiment=cfg)[0]["code"] == "cfg = experiment.copy()"
    assert "not installed" in fixes("import seaborrn")[0]["text"]
    nest = "from pybotevolver.studio import watch, with_fitness\nimport numpy as np\ndef f(world):\n    return np.linalg.norm(world.robot_pos - world.nest_pos[:, :1], axis=-1)\nwatch(with_fitness(experiment, f))"
    assert "not in this world" in fixes(nest, experiment=cfg)[0]["text"]
    assert fixes("1 / 0") == []


# ------------------------------------------------------------------------------- short examples
@pytest.mark.parametrize("example", [f[:-3] for f in sorted(os.listdir(library.FOLDER)) if f.endswith(".py")])
def test_every_short_example_runs(example, tmp_path, monkeypatch):
    plt = pytest.importorskip("matplotlib")
    plt.use("Agg")
    monkeypatch.chdir(tmp_path)
    x = library.find(example)
    assert x["title"] and x["about"].endswith(".") and x["group"] in library.GROUPS
    assert x["cells"][0]["source"].startswith("## ") and "**Change it**" in x["cells"][-1]["source"]
    space = {"__name__": "__main__"}
    for k, c in enumerate(x["cells"]):
        if c["cell_type"] != "code":
            continue
        if k != x["start"]:                       # the page may give the experiment another name
            assert not any("experiment" in line.split("#", 1)[1] for line in c["source"].split("\n") if "#" in line)
        exec(compile(c["source"], example, "exec"), space)
        if k == x["start"]:
            assert tools.fits(x["needs"], lab.abilities(space["experiment"])), "its own experiment must fit"
            population = space["experiment"]["--population"]
            for key, value in (("size", 12), ("generations", 2), ("episodes", 1)):
                population.set(key, value)
    sys.modules["matplotlib.pyplot"].close("all") if "matplotlib.pyplot" in sys.modules else None


def test_a_light_that_moves_is_recorded():
    x = library.find("45-own-world")
    space = {}
    for c in x["cells"][:3]:
        if c["cell_type"] == "code":
            exec(c["source"], space)
    d = watch(space["circling"]).data()
    assert len(d["light_pos"]) == 2 * d["frames"] and "light_pos" not in watch(experiment()).data()


# ------------------------------------------------------------------------------- what cells need, and hints for a program
def test_what_a_cell_makes_and_needs():
    a = links.analyse("import numpy as np\nfrom pybotevolver.studio import train\n\nresult = train(experiment)")
    assert a["makes"] == ["result"] and a["needs"] == ["experiment"] and set(a["imports"]) == {"np", "train"} and a["stage"] == "train"
    assert links.analyse("x = [i for i in y]\ndef f(a):\n    return a + w")["needs"] == ["w", "y"]
    assert links.analyse("x = (")["makes"] == []
    a = links.analyse(tools.write("experiment", {})["code"])
    assert a["stage"] == "setup" and "find the light" in a["summary"]


def review(code, cfg, goal=None):
    space = dict(experiment=cfg)
    exec(code, space)
    return coach.review("robot", by_hand(cfg, space["robot"]), goal)


def test_the_coach_checks_a_program_and_never_gives_the_answer():
    cfg = experiment()
    empty = review("def robot(me):\n    pass", cfg)
    failed = [c for c in empty["checks"] if not c["ok"]]
    assert failed
    for c in failed:
        assert "?" in c["ask"] and c["hint"] and ("___" in c["pattern"] or c["id"].startswith("read-"))
    good = review("""
def robot(me):
    light = me.sense("light")
    if light.front and light.front == light.strongest:
        me.wheels(1, 1)
    elif light.left > light.right:
        me.wheels(-0.3, 0.3)
    else:
        me.wheels(0.3, -0.3)""", cfg)
    assert sum(c["ok"] for c in good["checks"]) > sum(c["ok"] for c in empty["checks"])
    for task, robot in (("forage", "basic"), ("spread", "epuck2"), ("light", "kilobot"), ("cross", "crazyflie")):
        other = tasks.build_config(tasks.clean_setup(dict(task=task, robot=robot)))
        assert all("___" in c["pattern"] for c in review("def robot(me):\n    pass", other)["checks"] if "me.sense" not in c["pattern"])


# ------------------------------------------------------------------------------- files
def test_examples_are_up_to_date():
    for e in files.examples():
        with open(os.path.join(files.EXAMPLES, e["id"] + ".ipynb"), encoding="utf-8") as f:
            cells = files.tidy(json.load(f))["cells"]
        for c in cells:
            if c["cell_type"] == "code":
                compile(c["source"], e["id"], "exec")
                made = c["metadata"].get("studio")
                if made:                           # after a change to a tool, its cells must be written again
                    assert tools.write(made["tool"], made["values"])["code"] == made["code"] == c["source"]


def test_folder(tmp_path):
    folder = files.Folder(str(tmp_path / "with space"))
    a = folder.create("Olá / mundo?")
    assert a == "Olá mundo" and folder.create("Olá mundo") == "Olá mundo 2"
    version = folder.version(a)
    nb = folder.read(a)
    nb["cells"][0]["source"] = "print('é')\n!ls"
    new = folder.write(a, nb, version)
    with pytest.raises(files.FileError, match="somewhere else"):
        folder.write(a, nb, version)
    assert folder.read(a)["cells"][0]["source"] == "print('é')\n!ls" and new != version
    assert files.script(nb) == "# %%\nprint('é')\n# !ls\n"
    assert folder.rename(a, "b") == "b" and {x["name"] for x in folder.list()} == {"b", "Olá mundo 2"}
    with pytest.raises(files.FileError):
        folder.rename("b", "Olá mundo 2")
    for bad in ("../b", ".b", "", "a/b", "b.ipynb"):
        with pytest.raises(files.FileError):
            folder.read(bad)
    folder.delete("b")
    assert len(folder.list()) == 1


def test_notebooks_of_jupyter_can_be_read():
    nb = files.tidy(dict(nbformat=4, nbformat_minor=0, metadata={}, cells=[
        dict(cell_type="code", source=["a\n", "b"], outputs=[dict(output_type="stream", name="stdout", text=["1\n", "2"])]),
        dict(cell_type="markdown", source="x")]))
    assert nb["cells"][0]["source"] == "a\nb" and nb["cells"][0]["outputs"][0]["text"] == "1\n2"
    assert nb["cells"][0]["id"] != nb["cells"][1]["id"]
    with pytest.raises(files.FileError):
        files.tidy(dict(worksheets=[]))


# ------------------------------------------------------------------------------- running code
class Notebook:
    def __init__(self, folder):
        self.kernel, self.since, self.count = KernelProcess(str(folder)), 0, 0

    def start(self, *codes):
        cells = []
        for code in codes:
            self.count += 1
            cells.append(dict(id=f"c{self.count}", code=code))
        self.kernel.run(cells)
        return cells[-1]["id"]

    def until(self, test, seconds=60):
        """The events up to the first one that passes ``test``."""
        out, end = [], time.time() + seconds
        while time.time() < end:
            new = self.kernel.wait(self.since, 1)["events"]
            for e in new:
                out.append(e)
                self.since = e["seq"]
                if test(e):
                    return out
        raise AssertionError(f"Nothing happened after {out[-3:]}")

    def run(self, code):
        cell = self.start(code)
        events = self.until(lambda e: e["type"] == "done" and e["cell"] == cell)
        return dict(ok=events[-1]["ok"], variables=events[-1]["variables"], error=next((e for e in events if e["type"] == "error"), None),
                    text="".join(e["text"] for e in events if e["type"] == "stream"),
                    shown=[e["data"] for e in events if e["type"] == "display"])


@pytest.fixture(scope="module")
def notebook(tmp_path_factory):
    n = Notebook(tmp_path_factory.mktemp("kernel"))
    yield n
    n.kernel.close()


def test_running_cells(notebook):
    r = notebook.run("x = 41\nprint('hello')\nx + 1")
    assert r["ok"] and r["text"] == "hello\n" and r["shown"] == [{"text/plain": "42"}]
    assert ["x", "int", "41"] in r["variables"]
    assert notebook.run("x;")["shown"] == [] and notebook.run("")["ok"]
    r = notebook.run("def f():\n    return 1 / 0\n\nf()")
    assert not r["ok"] and r["error"]["name"] == "ZeroDivisionError" and r["error"]["line"] == 2      # where it went wrong
    assert "return 1 / 0" in r["error"]["traceback"] and "kernel.py" not in r["error"]["traceback"]
    assert notebook.run("prnt(1)")["error"]["hints"][0]["code"] == "print(1)"
    assert notebook.run("a = 1\nb = (")["error"]["name"] == "SyntaxError"
    assert "does not work here" in notebook.run("input()")["error"]["value"]
    assert notebook.run("!echo from the shell")["text"] == "from the shell\n"
    assert notebook.run("%magic")["error"]["name"] == "NameError"
    assert "len(obj, /)" in notebook.run("len?")["text"]
    assert len(notebook.run("print('y' * 10**6)")["text"]) < 300_000
    assert notebook.kernel.ask("complete", "x.bit_l")["names"] == ["bit_length"]
    assert notebook.kernel.ask("inspect", "x")["text"] == "x = 41" and notebook.kernel.ask("inspect", "nope")["text"] == ""


def test_the_page_gets_hints_for_a_program(notebook):
    assert notebook.run(tools.write("experiment", {})["code"])["ok"]
    cell = notebook.start(tools.write("program", dict(what="experiment"))["code"])
    events = notebook.until(lambda e: e["type"] == "done" and e["cell"] == cell)
    guide = next(e["guide"] for e in events if e["type"] == "guide")
    assert guide["goal"] == "light" and any(not c["ok"] for c in guide["checks"])
    assert notebook.kernel.describe()["ran"][cell]["n"] == events[-1]["n"]
    assert "Fill in the blanks" in notebook.run("1 + ___")["error"]["hints"][0]["text"]


def test_an_error_leaves_out_the_cells_that_wait(notebook):
    notebook.start("1 / 0", "never = 1")
    events = notebook.until(lambda e: e["type"] == "skipped")
    assert events[-1]["cells"] == [f"c{notebook.count}"] and "never" not in str(notebook.run("0")["variables"])


def test_figures(notebook):
    pytest.importorskip("matplotlib")
    r = notebook.run("import matplotlib.pyplot as plt\nplt.plot([1, 2])\nplt.show()\nprint('x')\nplt.plot([2, 1])")
    assert [list(d)[0] for d in r["shown"]] == ["image/png", "image/png"] and r["ok"]


SMALL = """from pybotevolver import parse_conf_string
import numpy as np
experiment = parse_conf_string('''%s''')
"""


def test_training_with_own_functions_and_stopping_it(notebook):
    text = tools.conf_text(experiment(population=20, generations=200, episodes=1, network="ctrnn"))
    assert notebook.run(SMALL % text)["ok"]
    cell = notebook.start("""from pybotevolver.studio import *
def near(world):
    return 1 - np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1) / 6
mine = with_fitness(experiment, near)
result = train(mine)""")
    kind = "application/vnd.pybotevolver.training+json"
    notebook.until(lambda e: e["type"] == "display" and len(e["data"][kind]["rows"]) >= 3)
    notebook.kernel.interrupt()
    events = notebook.until(lambda e: e["type"] == "done" and e["cell"] == cell)
    last = [e for e in events if e["type"] == "display"][-1]["data"][kind]
    assert events[-1]["ok"] and last["state"] == "stopped" and last["replay"] and 3 <= len(last["rows"]) < 200
    r = notebook.run("evaluate(result, episodes=5)")
    assert len(r["shown"][0]["application/vnd.pybotevolver.scores+json"]["scores"]) == 5
    assert ["near", "function", ""] in r["variables"] and any(v[:2] == ["result", "result"] for v in r["variables"])


def test_endless_loops_can_be_stopped(notebook):
    cell = notebook.start("print('go')\nwhile True: pass")
    notebook.until(lambda e: e["type"] == "stream")
    notebook.kernel.interrupt()
    events = notebook.until(lambda e: e["type"] == "done" and e["cell"] == cell)
    assert events[-2]["name"] == "Stopped" and notebook.run("x")["ok"]


def test_a_page_that_opens_later_gets_what_it_missed(notebook):
    notebook.run("print('one')")
    notebook.kernel.seen = notebook.since
    assert notebook.kernel.describe()["since"] == notebook.since
    before = notebook.since
    notebook.run("print('two')")
    since = notebook.kernel.describe()["since"]
    kinds = [e["type"] for e in notebook.kernel.wait(since, 0)["events"]]
    assert since >= before and kinds == ["start", "stream", "done"]


def test_the_end_of_python_is_told_and_restarting_works(notebook):
    r = notebook.run("import os\nos._exit(3)")
    assert not r["ok"] and r["error"]["name"] == "Python stopped"
    assert notebook.run("'x' in globals()")["shown"] == [{"text/plain": "False"}]
    notebook.run("x = 1")
    notebook.kernel.restart()
    assert notebook.run("'x' in globals()")["shown"] == [{"text/plain": "False"}]


# ------------------------------------------------------------------------------- server
@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    s = make_server(str(tmp_path_factory.mktemp("studio")), port=0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s
    s.app.close()
    s.shutdown()
    s.server_close()


def call(server, path, method="GET", body=None, cookie=True, header=True):
    port = server.server_address[1]
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method, data=None if body is None else json.dumps(body).encode())
    if cookie:
        req.add_header("Cookie", f"studio-{port}={server.token if cookie is True else cookie}")
    if header:
        req.add_header("X-Studio", "1")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_only_who_has_the_token_gets_in(studio):
    for path in ("/", "/api/notebooks", "/static/studio.js"):
        assert call(studio, path, cookie=False)[0] == 403 and call(studio, path, cookie="wrong")[0] == 403
        assert call(studio, path)[0] == 200
    assert call(studio, "/?token=wrong", cookie=False)[0] == 403
    assert call(studio, "/api/notebooks", "POST", {}, cookie=False)[0] == 403
    # with the cookie but from the page of another site, which cannot send the header
    assert call(studio, "/api/notebooks", "POST", {}, header=False)[0] == 403
    assert studio.server_address[0] == "127.0.0.1"


def test_static_files(studio):
    for name in ("studio.css", "codemirror.js", "arena.js", "chart.js", "results.js"):
        assert call(studio, "/static/" + name)[0] == 200
    for name in ("../server.py", "%2e%2e/server.py", "app.js", ""):
        assert call(studio, "/static/" + name)[0] == 404


def test_a_notebook_over_http(studio):
    def ok(*a):
        status, raw = call(studio, *a)
        assert status in (200, 201), raw
        return json.loads(raw)
    c = ok("/api/catalogue")
    assert "PhototaxisEnvironment" in c["words"] and len(c["examples"]) == 6 and c["library"]["items"] and {t["id"] for t in c["tools"]} >= {"experiment", "program"}
    name = ok("/api/notebooks", "POST", dict(example=c["examples"][0]["id"]))["name"]
    at = "/api/notebooks/" + urllib.parse.quote(name)
    d = ok(at)
    cells = [x for x in d["notebook"]["cells"] if x["cell_type"] == "code"]
    ok(at + "/run", "POST", dict(cells=[dict(id=x["id"], code=x["source"]) for x in cells]))
    since, done, shown = 0, [], []
    while len(done) < len(cells):
        r = ok(f"{at}/events?since={since}&wait=5")
        since = r["last"]
        done += [e for e in r["events"] if e["type"] == "done"]
        shown += [k for e in r["events"] if e["type"] == "display" for k in e["data"]]
    assert all(e["ok"] for e in done) and any("training" in k for k in shown) and any("replay" in k for k in shown)
    saved = ok(at, "PUT", dict(notebook=d["notebook"], version=d["version"], seen=since))
    assert call(studio, at, "PUT", dict(notebook=d["notebook"], version=d["version"]))[0] == 409
    assert ok(at)["version"] == saved["version"] and ok(at)["kernel"]["since"] == since
    assert b"# %% [markdown]" in call(studio, at + "/script")[1]
    new = "/api/notebooks/" + ok(at + "/rename", "POST", dict(name="renamed"))["name"]
    assert ok(new)["kernel"]["state"] == "ready" and call(studio, at)[0] == 404      # Python went with it
    made = ok("/api/notebooks", "POST", dict(library="12-memory"))["name"]
    assert made == "Remember something" and "me.memory" in json.dumps(ok("/api/notebooks/" + urllib.parse.quote(made))["notebook"])
    ok("/api/notebooks/" + urllib.parse.quote(made), "DELETE")
    assert call(studio, "/api/notebooks", "POST", dict(library="../server"))[0] == 404
    assert ok("/api/analyse", "POST", dict(cells=[dict(id="a", code="x = y")]))["a"]["needs"] == ["y"]
    assert ok("/api/preview", "POST", dict(setup=dict(task="light", method="evolution")))["robots"] == 5
    assert call(studio, "/api/preview", "POST", dict(setup=dict(task="nothing")))[0] == 400
    assert ok("/api/write", "POST", dict(tool="train", values={}))["makes"] == {"result": "result"}
    assert call(studio, "/api/write", "POST", dict(tool="train", values=dict(name="1")))[0] == 400
    ok(new, "DELETE")
    assert ok("/api/notebooks") == []


def test_experiment_text_is_an_experiment_file():
    cfg = experiment("forage")
    assert parse_conf_string(tools.conf_text(cfg)).to_dict() == cfg.to_dict()
