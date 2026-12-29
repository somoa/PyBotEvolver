"""The forms of the page that write code.

Each tool lists its fields and has a function that turns their values into a cell. The page builds the form from the
fields, so a new tool needs no JavaScript: write a function and add it to :data:`TOOLS`. Fields are the settings of
:mod:`pybotevolver.web.tasks`, whose ``needs`` say which experiments they work with, plus ``variable`` (a name from the notebook that holds an ``of``: ``experiment``,
``result`` or ``any``, which includes robots programmed by hand), ``name`` (a new name), ``values`` (numbers
separated by commas) and ``setup`` (the robot, the task and the training, as in the Swarm Lab).
"""
from __future__ import annotations

import keyword
import re
import textwrap
from typing import Any, Callable, Dict, List, Mapping

from ..config import Args, Config
from ..web import tasks
from ..web.tasks import choice, extra, number, only

SECTIONS = {"--robots": "The robots: how many, what they sense and what they can do",
            "--controllers": "What drives them: a neural network from every sensor to every actuator",
            "--environment": "The world. A step lasts 0.1 s",
            "--evaluation": "What makes a good swarm",
            "--population": "The evolution",
            "--behaviour": "What makes two behaviours different",
            "--rl": "The deep reinforcement learning",
            "--random-seed": "Where all the random numbers come from"}


def variable(key, label, of, default, help=""):
    return dict(key=key, label=label, type="variable", of=of, default=default, help=help)


def name(key, label, default, help=""):
    return dict(key=key, label=label, type="name", default=default, help=help)


def fits(needs, has) -> bool:
    """Whether an experiment with these ``abilities`` has all that is needed. ``"!x"`` is no ``x``, ``"x|y"`` is one of the two."""
    return all(any((x[1:] not in has) if x.startswith("!") else x in has for x in need.split("|")) for need in needs)


def suited(field, **needs):
    """A choice whose options are only offered for experiments that have what each needs, see :func:`fits`."""
    return dict(field, options=[dict(o, needs=needs[o["value"]]) if o["value"] in needs else o for o in field["options"]])


# ------------------------------------------------------------------------------- experiment
def conf_text(cfg: Config) -> str:
    """The experiment file, with each sensor and actuator on one line and a comment for each section."""
    def value(v) -> str:
        return f"({v.to_string().replace(',', ', ')})" if isinstance(v, Args) or any(c in v for c in ",=()") else v

    def lines(args: Args, depth: int) -> List[str]:
        out, plain = [], []
        pad = "    " * depth
        for k, v in args.items():
            sub = v if isinstance(v, Args) else Args(v) if "=" in v else None
            if sub is not None and any("=" in str(x) or isinstance(x, Args) for _, x in sub.items()):
                out.append(f"{pad}{k}=(\n" + ",\n".join(lines(sub, depth + 1)) + f"\n{pad})")
            elif sub is not None:
                out.append(f"{pad}{k}={value(sub)}")
            else:
                plain.append(f"{k}={value(v)}" if v != "" else k)
        if depth > 1 and not out:
            return [pad + x for x in plain]
        return ([pad + ", ".join(plain)] if plain else []) + out

    parts = []
    for key, args in cfg.sections.items():
        if "=" not in (args.raw or args.to_string()):        # one value, such as the random seed
            parts.append((f"# {SECTIONS[key]}\n" if key in SECTIONS else "") + f"{key} {args.raw or args.to_string()}")
            continue
        body = ",\n".join(lines(args, 1))
        body = "\n".join(y for x in body.split("\n") for y in (textwrap.wrap(
            x, 110, subsequent_indent=x[:len(x) - len(x.lstrip())] + ("    " if x.lstrip().split("=")[0][-1:].isdigit() else ""),
            break_long_words=False, break_on_hyphens=False) or [""]))
        parts.append((f"# {SECTIONS[key]}\n" if key in SECTIONS else "") + f"{key}\n{body}")
    return "\n\n".join(parts)


def _experiment(v):
    setup = v["setup"]
    cfg = tasks.build_config(setup)
    cfg.sections.pop("--executor", None)
    cfg.sections.pop("--evolution", None)
    if setup["training"].get("selection") not in ("novelty", "map"):
        cfg.sections.pop("--behaviour", None)
    about = f"{tasks.robot(setup['robot'])['name']}: {tasks.task(setup['task'])['name'].lower()}"
    return f'''from pybotevolver import parse_conf_string

# {about}
{v["name"]} = parse_conf_string("""
{conf_text(cfg)}
""")'''


# ------------------------------------------------------------------------------- watch, train, evaluate
def _options(v, *defaults):
    return "".join(f", {k}={v[k]!r}" for k, usual in defaults if v[k] != usual)


def _watch(v):
    return f"from pybotevolver.studio import watch\n\nwatch({v['what']}{_options(v, ('seed', 1), ('robots', 0), ('stopped', 0), ('blind', 0))})"


def _train(v):
    label = f", name={v['label']!r}" if v["label"] else ""
    return f"from pybotevolver.studio import train\n\n{v['name']} = train({v['what']}{label})"


def _evaluate(v):
    return (f"from pybotevolver.studio import evaluate\n\n{v['name']} = evaluate({v['what']}"
            f"{_options(v, ('layouts', 50), ('robots', 0), ('stopped', 0), ('blind', 0))})\n{v['name']}")


def _curves(v):
    names = [v["first"], v["second"]]
    if names[0] == names[1]:
        raise ValueError("Choose two different results")
    return "from pybotevolver.studio import curves\n\ncurves({%s})" % ", ".join(f'"{x}": {x}' for x in names)


SWEEPS = {"robots": ("Number of robots", '["--robots"].set("numberofrobots", value)', "robots"),
          "size": ("Population size", '["--population"].set("size", value)', "networks in the population"),
          "samples": ("Trials per network", '["--population"].set("samples", value)', "trials per network"),
          "mutation": ("Mutation rate", '["--population"].set("mutationrate", value)', "mutation rate"),
          "steps": ("Trial length, in steps", '["--environment"].set("steps", value)', "steps in a trial"),
          "seed": ("Random seed", '["--random-seed"] = str(value)', "random seed")}


def _sweep(v):
    _, code, label = SWEEPS[v["setting"]]
    if v["setting"] != "mutation" and any(x != int(x) or x < 1 for x in v["values"]):
        raise ValueError(f"{SWEEPS[v['setting']][0]} needs whole numbers above 0")
    return f'''import matplotlib.pyplot as plt
from pybotevolver.studio import evaluate, train

{v["name"]} = {{}}
for value in {v["values"]}:
    variant = {v["what"]}.copy()
    variant{code}
    trained = train(variant, name=f"{label}: {{value}}", live=False)
    {v["name"]}[value] = evaluate(trained)

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(list({v["name"]}), [s.mean for s in {v["name"]}.values()], [s.sd for s in {v["name"]}.values()], marker="o", capsize=4)
ax.set(xlabel="{label}", ylabel="score on new layouts")'''


# ------------------------------------------------------------------------------- programming the robots
SENSED = [("light", "the light"), ("nest", "the nest"), ("food", "the food"), ("robots", "other robots")]
OBSTACLES = [("infrared", "its infrared sensors"), ("walls", "its wall sensor"), ("new", "a wall sensor that this adds"),
             ("robots", "its robot sensor (it does not see walls)")]


def _program(v):
    f, s, uses, what = v["name"], v["sensor"], "by_hand", v["what"]
    if v["behaviour"] == "follow":
        body = f'''
def {f}(me):
    """Drive towards {dict(SENSED)[s]}."""
    {s} = me.sense("{s}")
    if {s}.strongest == 0:       # nothing in sight: look around in a wide curve
        me.wheels(1, 0.8)
    elif {s}.front == {s}.strongest:
        me.wheels(1, 1)
    elif {s}.left > {s}.right:
        me.wheels(-0.3, 0.3)
    else:
        me.wheels(0.3, -0.3)
'''
    elif v["behaviour"] == "avoid":
        near = "walls" if v["obstacles"] == "new" else v["obstacles"]
        if v["obstacles"] == "new":
            uses, what = "by_hand, with_sensor", "seeing"
        body = f'''
def {f}(me):
    """Drive around and turn away from things, using {dict(infrared="its infrared sensors", walls="its wall sensor", robots="its robot sensor")[near]}."""
    near = me.sense("{near}")
    if near.front > 0.3 and "turn" not in me.memory:
        me.memory["turn"] = 1 if near.right > near.left else -1     # choose a side and stick to it
    if near.front <= 0.3:
        me.memory.pop("turn", None)
        me.wheels(1, 1)
    else:
        me.wheels(-0.5 * me.memory["turn"], 0.5 * me.memory["turn"])
'''
    elif v["behaviour"] == "forage":
        body = f'''
def go_to(me, target):
    if target.strongest == 0:       # nothing in sight: look around in a wide curve
        me.wheels(1, 0.8)
    elif target.front == target.strongest:
        me.wheels(1, 1)
    elif target.left > target.right:
        me.wheels(-0.3, 0.3)
    else:
        me.wheels(0.3, -0.3)


def {f}(me):
    """Bring food to the nest."""
    nest = me.sense("nest")
    if me.sense("carrying")[0]:
        go_to(me, nest)
        me.pick(nest.strongest < 0.93)       # let go once it is well inside the nest
    else:
        go_to(me, me.sense("food"))
        me.pick(True)
'''
    elif v["behaviour"] == "kilobot":
        body = f'''
def {f}(me):
    """Swing left and right, and change side whenever it gets darker. This climbs towards the light."""
    brightness, brighter = me.sense("KilobotLightSensor")
    side = me.memory.get("side", 0)
    if brighter < 0 and me.time - me.memory.get("changed", 0) > 1:
        side = 1 - side
        me.memory.update(side=side, changed=me.time)
    if side:
        me.motors(1, 0.6)
    else:
        me.motors(0.6, 1)
'''
    elif v["behaviour"] == "fly":
        body = f'''
def {f}(me):
    """Called for every robot, 10 times per second of the trial."""
    # me.sense("infrared") is what a sensor reads. It has .front, .left, .back, .right and .strongest, from 0 to 1.
    # me.memory is a dict that the robot keeps during the trial. me.time is in seconds. me.number is which robot it is.
    me.fly(0.3, 0.1, 0)       # forward, turn left and climb, from -1 to 1
'''
    elif v["behaviour"] == "motors":
        body = f'''
def {f}(me):
    """Called for every robot, 10 times per second of the trial."""
    # me.memory is a dict that the robot keeps during the trial. me.time is in seconds. me.number is which robot it is.
    me.motors(1, 1)       # the left and right vibration motor, from 0 to 1
'''
    else:
        body = f'''
def {f}(me):
    """Called for every robot, 10 times per second of the trial."""
    # me.sense("light") is what a sensor reads. It has .front, .left, .back, .right and .strongest, from 0 to 1.
    #     Others: "robots", "food", "nest", "walls", "infrared", "carrying"
    # me.memory is a dict that the robot keeps during the trial. me.time is in seconds. me.number is which robot it is.
    me.wheels(0.5, 0.5)       # left and right, from -1 to 1
'''
    if what == "seeing":
        body += f'''

# The same robots with one more sensor: how close the walls are in 8 directions, up to 1 metre away
seeing = with_sensor({v["what"]}, "WallRaySensor", range=1, numbersensors=8, angle=45)
'''
    return f'''from pybotevolver.studio import {uses}, watch

{body}

{v["made"]} = by_hand({what}, {f})
watch({v["made"]})'''.replace("\n\n\n\n", "\n\n\n")


PARTS = [("light", "Reach the light", 1, "close to the light: 1 on it, 0 an arena's width away",
          "distance = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)", "(1 - distance / world.width)"),
         ("nest", "Stay near the nest", 0, "close to the nest: 1 at its centre, 0 an arena's width away",
          "from_nest = np.linalg.norm(world.robot_pos - world.nest_pos[:, :1], axis=-1)", "(1 - from_nest / world.width)"),
         ("together", "Stay together", 0, "close to the others: 1 at the centre of the swarm, 0 an arena's width away",
          "from_centre = np.linalg.norm(world.robot_pos - world.robot_pos.mean(axis=1, keepdims=True), axis=-1)",
          "(1 - from_centre / world.width)"),
         ("carry", "Carry food", 0, "carrying a piece of food", "", "(world.carrying >= 0)"),
         ("fast", "Move fast", 0, "speed: 1 with both wheels at full speed forwards",
          "speed = np.clip(world.wheel.mean(axis=-1), 0, None)", "speed / max(speed.max(), 1e-9)"),
         ("touch", "Touch nothing", 0.5, "touching a wall or another robot costs points", "", "world.collided")]


# What the parts need. A part with "usual" gets that value in experiments that have what it says
NEEDS = {"light": dict(needs=["a light"]), "nest": dict(needs=["a nest"]),
         "together": dict(usual=dict(value=1, needs=["!a light", "!some food"])),
         "carry": dict(needs=["some food"], usual=dict(value=1, needs=["some food"])), "fast": dict(needs=["wheels"])}


def _fitness(v):
    lines = []
    for key, _, _, about, before, points in PARTS:
        if v[key]:
            lines.append(f"    # {about}\n" + (f"    {before}\n" if before else "")
                         + f"    points {'-' if key == 'touch' else '+'}= {v[key]:g} * {points}\n")
    if not lines:
        lines = ["    # points += ...\n"]
    return f'''import numpy as np
from pybotevolver.studio import with_fitness


def {v["name"]}(world):
    """The points of every robot in this step. Many worlds are simulated at once: a row for each, a column for each robot."""
    points = np.zeros((world.E, world.N))

{chr(10).join(lines)}
    return points


{v["made"]} = with_fitness({v["what"]}, {v["name"]})'''


SENSORS = {
    "nest": ("How close the nest is", "How close the nest is: 1 at its centre, 0 an arena's width away.",
             "distance = np.linalg.norm(world.robot_pos - world.nest_pos[:, :1], axis=-1)\n    return np.clip(1 - distance / world.width, 0, 1)"),
    "light": ("How close the light is", "How close the light is: 1 on it, 0 an arena's width away.",
              "distance = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)\n    return np.clip(1 - distance / world.width, 0, 1)"),
    "neighbours": ("How crowded it is", "The share of the other robots that are within half a metre.",
                   "apart = world.robot_pos[:, :, None] - world.robot_pos[:, None, :]       # from every robot to every robot\n"
                   "    near = np.linalg.norm(apart, axis=-1) < 0.5\n    return (near.sum(axis=-1) - 1) / max(world.N - 1, 1)     # without itself"),
    "clock": ("How late it is", "A clock: 0 at the start of the trial, 1 at the end.",
              "return np.full((world.E, world.N), world.time / world.steps)"),
    "touch": ("Whether it touches something", "1 while the robot touches a wall or another robot.",
              "return world.collided.astype(float)"),
}


def _sensor(v):
    _, about, code = SENSORS[v["senses"]]
    return f'''import numpy as np
from pybotevolver.studio import with_sensor


def {v["name"]}(world):
    """{about}

    Returns a number from 0 to 1 for every robot. Many worlds are simulated at once: a row for each, a column for each robot."""
    {code}


{v["made"]} = with_sensor({v["what"]}, {v["name"]})'''


MEASURES = {"light": ("Distance to the light", "np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1).mean(axis=1)", "metres to the light"),
            "spread": ("Distance from the middle of the swarm",
                       "np.linalg.norm(world.robot_pos - world.robot_pos.mean(axis=1, keepdims=True), axis=-1).mean(axis=1)",
                       "metres from the middle of the swarm"),
            "food": ("Food delivered", 'world.stats["foraged"].copy()', "food delivered"),
            "touch": ("Robots touching something", "world.collided.mean(axis=1)", "share of robots touching something")}


def _chart(v):
    if v["kind"] == "paths":
        return f"from pybotevolver.studio import watch\n\nwatch({v['what']}).plot()          # where each robot went, ending in a dot"
    if v["kind"] == "scores":
        return f"from pybotevolver.studio import evaluate\n\nevaluate({v['what']}, layouts=200).plot()"
    _, code, label = MEASURES[v["measure"]]
    return f'''import matplotlib.pyplot as plt
import numpy as np
from pybotevolver import make_simulator

# 20 worlds side by side, each with its own layout
sim = make_simulator({v["what"]}.experiment, seeds=range(1, 21), genome={v["what"]}.genome)
world = sim.world
measured = []
for step in range(sim.steps):
    sim.step()
    measured.append({code})     # one number per world
measured = np.array(measured)

seconds = np.arange(1, sim.steps + 1) * world.dt
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(seconds, measured, color="tab:blue", alpha=0.2)
ax.plot(seconds, measured.mean(axis=1), color="tab:blue", linewidth=2.5)
ax.set(xlabel="seconds", ylabel="{label}", title="20 trials and their average")'''


# ------------------------------------------------------------------------------- the list
WHAT = "The name of an experiment or of a result of training."
CHANGES = [extra(number("robots", "Robots", 0, 0, 40, help="0 keeps the number in the experiment.")),
           extra(number("stopped", "Robots that stop halfway", 0, 0, 40)),
           extra(number("blind", "Robots that lose their sensors", 0, 0, 40, help="Halfway through the trial."))]
MADE = "The original experiment stays as it is."

TOOLS: List[Dict[str, Any]] = [
    dict(id="experiment", name="Experiment", group="Set up", write=_experiment, makes=dict(name="experiment"),
         about="Choose a robot, a task and a way to train. You get the experiment as text that you can edit.",
         fields=[name("name", "Name", "experiment"), dict(key="setup", type="setup", label="")]),
    dict(id="fitness", name="Your own score", group="Set up", write=_fitness, makes=dict(made="experiment"),
         about="A function that gives points to the robots. Training looks for robots that get many.",
         fields=[variable("what", "Experiment", "experiment", "experiment")]
         + [dict(number(k, label, d, 0, 3, 0.5), **NEEDS.get(k, {})) for k, label, d, *_ in PARTS]
         + [name("name", "Name of the function", "my_score"), name("made", "Name of the new experiment", "scored", MADE)]),
    dict(id="sensor", name="Your own sensor", group="Set up", write=_sensor, makes=dict(made="experiment"),
         about="A function that tells each robot something. The neural network gets it as one more input.",
         fields=[variable("what", "Experiment", "experiment", "experiment"),
                 suited(choice("senses", "What it senses", "neighbours", [(k, x[0]) for k, x in SENSORS.items()]),
                        nest=["a nest"], light=["a light"]),
                 name("name", "Name of the function", "my_sensor"), name("made", "Name of the new experiment", "sensing", MADE)]),
    dict(id="program", name="Program a robot", group="Run", write=_program, makes=dict(made="program"),
         about="Drive the robots with your own rules instead of a neural network.",
         fields=[variable("what", "Experiment", "experiment", "experiment"),
                 suited(choice("behaviour", "Start from", "follow", [
                     ("follow", "Drive towards something"), ("avoid", "Drive around, avoid things"), ("forage", "Collect food"),
                     ("kilobot", "Climb towards the light"), ("blank", "An empty program for wheels"),
                     ("motors", "An empty program for a Kilobot"), ("fly", "An empty program for a flying robot")]),
                        follow=["wheels", "light|nest|food|robots"], avoid=["wheels"], forage=["wheels", "food", "nest", "carrying", "pick"],
                        kilobot=["motors", "KilobotLightSensor"], blank=["wheels"], motors=["motors"], fly=["fly"]),
                 only(suited(choice("sensor", "Towards", "light", SENSED), **{k: [k] for k, _ in SENSED}), behaviour=("follow",)),
                 only(suited(choice("obstacles", "Seen with", "new", OBSTACLES), infrared=["infrared"], walls=["walls"],
                             new=["!infrared", "!walls"], robots=["robots"]), behaviour=("avoid",)),
                 name("name", "Name of the program", "robot"), name("made", "Name of the new swarm", "programmed", MADE)]),
    dict(id="watch", name="Watch a trial", group="Run", write=_watch, makes={},
         about="Simulate one trial and play it. Click a robot to see what it senses.",
         fields=[variable("what", "What to watch", "any", "experiment", WHAT + " Robots that nobody has trained are driven by a random network."),
                 number("seed", "Layout", 1, 1, 9999, help="Another number puts the robots and everything else in other places.")] + CHANGES),
    dict(id="train", name="Train", group="Run", write=_train, makes=dict(name="result"),
         about="Evolution or deep RL, whichever the experiment says. Watch it learn, and stop it when you like.",
         fields=[variable("what", "Experiment", "experiment", "experiment"), name("name", "Name of the result", "result"),
                 dict(key="label", label="Label in charts", type="text", default="", help="Optional.")]),
    dict(id="evaluate", name="Test", group="Analyse", write=_evaluate, makes=dict(name="scores"),
         about="Score a controller on layouts it has never seen. They are the same for every controller.",
         fields=[variable("what", "What to test", "any", "result", WHAT), number("layouts", "Layouts", 50, 10, 500, 10),
                 name("name", "Name of the scores", "scores")] + CHANGES),
    dict(id="curves", name="Compare learning", group="Analyse", write=_curves, makes={},
         about="Two learning curves in one chart.",
         fields=[variable("first", "First result", "result", "result"), variable("second", "Second result", "result", "result2")]),
    dict(id="chart", name="Chart", group="Analyse", write=_chart, makes={}, about="Matplotlib code to start your own chart from.",
         fields=[variable("what", "Result", "result", "result"),
                 choice("kind", "Show", "paths", [("paths", "Where the robots went"), ("scores", "Scores on 200 layouts"),
                                                 ("time", "Something during the trial")]),
                 only(suited(choice("measure", "Measure", "spread", [(k, x[0]) for k, x in MEASURES.items()]), light=["a light"],
                             food=["deliveries"]), kind=("time",))]),
    dict(id="sweep", name="Try several values", group="Analyse", write=_sweep, makes=dict(name="scores"),
         about="Train once for each value of a setting and chart the scores.",
         fields=[variable("what", "Experiment", "experiment", "experiment"),
                 suited(choice("setting", "Setting", "robots", [(k, x[0]) for k, x in SWEEPS.items()]),
                        size=["evolution"], samples=["evolution"], mutation=["evolution"]),
                 dict(key="values", label="Values", type="values", default="2, 5, 10", help="Up to 10 numbers separated by commas."),
                 name("name", "Name of the scores", "by_value")]),
]


def tool(key: Any) -> Dict[str, Any]:
    for t in TOOLS:
        if t["id"] == key:
            return t
    raise ValueError("Unknown tool")


def catalogue() -> List[Dict[str, Any]]:
    return [{k: v for k, v in t.items() if k != "write"} for t in TOOLS]


def clean(t: Dict[str, Any], values: Any) -> Dict[str, Any]:
    """Valid values for the fields of a tool. The code is made from them, so nothing else may get through."""
    if not isinstance(values, Mapping):
        raise ValueError("Settings must be an object")
    out: Dict[str, Any] = {}
    for f in t["fields"]:
        v = values.get(f["key"], f.get("default"))
        kind = f["type"]
        if kind in ("variable", "name"):
            v = str(v or "").strip()
            if not re.fullmatch(r"[^\W\d]\w*", v) or keyword.iskeyword(v):
                raise ValueError(f"{f['label']} must be a Python name: letters, digits and _, not starting with a digit")
        elif kind == "values":
            try:
                v = [float(x) for x in (v if isinstance(v, (list, tuple)) else str(v).split(",")) if str(x).strip()]
            except ValueError:
                raise ValueError(f"{f['label']} must be numbers separated by commas")
            if not 1 <= len(v) <= 10 or any(abs(x) > 1e9 or x != x for x in v):
                raise ValueError(f"{f['label']} must be 1 to 10 numbers")
            v = [int(x) if x == int(x) else x for x in v]
        elif kind == "text":
            v = str(v or "")[:80]
        elif kind == "setup":
            v = tasks.clean_setup(v or dict(task="light"))
        else:
            v = tasks.clean([f], {f["key"]: v})[f["key"]]
        out[f["key"]] = v
    return out


def write(key: Any, values: Any) -> Dict[str, Any]:
    """``{"code", "makes"}``: the cell, and the names it creates with what they hold. For an experiment also
    what it ``has``."""
    t = tool(key)
    v = clean(t, values)
    make: Callable = t["write"]
    out = dict(code=make(v), makes={v[k]: kind for k, kind in t["makes"].items()})
    if key == "experiment":                   # so that the page knows what fits before the cell has run
        from .lab import abilities
        out["has"] = abilities(tasks.build_config(v["setup"]))
    return out
