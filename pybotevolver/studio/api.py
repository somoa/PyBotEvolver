"""What the Help tab lists, and what the editor suggests while someone types.

An entry has a ``name`` as it is written in code, how to ``call`` it, what it is ``about`` and an ``example``. Examples of
functions are whole cells; the others are lines to put in a program or a score. ``needs`` is what an experiment must have
for it to work, see :func:`pybotevolver.studio.lab.abilities`. The tests run every example and check that nothing public
is missing here.
"""
from __future__ import annotations

import inspect
import re
from typing import Any, Dict, List

GITHUB = "https://github.com/somoa/PyBotEvolver/blob/main/docs/"


def entry(name: str, call: str, about: str, example: str = "", needs=()) -> Dict[str, Any]:
    return dict(name=name, call=call, about=about, example=example.strip("\n"), needs=list(needs))


SECTIONS: List[Dict[str, Any]] = [
    dict(id="functions", title="Functions", about="Import them from pybotevolver.studio. “what” is an experiment or a result of train.", items=[
        entry("watch", "watch(what, seed=1, robots=None, stopped=0, blind=0)",
              "Simulates one trial and shows it. seed is the layout. stopped robots break down halfway, and blind ones lose their sensors.",
              "from pybotevolver.studio import watch\n\nwatch(experiment, seed=2)"),
        entry("train", 'train(experiment, name="", live=True)',
              "Trains the robots: with deep RL if the experiment has an --rl section, otherwise with evolution. "
              "live=False leaves out the picture of the robots.",
              "from pybotevolver.studio import train\n\nresult = train(experiment)"),
        entry("evaluate", "evaluate(what, episodes=50, robots=None, stopped=0, blind=0)",
              "Scores it on layouts that it has never seen. They are the same every time, so that scores can be compared.",
              "from pybotevolver.studio import evaluate\n\nscores = evaluate(result, episodes=50)\nscores"),
        entry("curves", "curves(a, b)", "Up to three learning curves in one chart.",
              'from pybotevolver.studio import curves\n\ncurves({"first": result, "second": result2})'),
        entry("by_hand", "by_hand(experiment, program)",
              "A copy whose robots follow your program instead of a neural network. The program is called for each robot, 10 times per second.",
              """
from pybotevolver.studio import by_hand, watch


def robot(me):
    others = me.sense("robots")
    if others.left > others.right:
        me.wheels(0.2, 1)
    else:
        me.wheels(1, 0.2)


programmed = by_hand(experiment, robot)
watch(programmed)""", ["robots", "wheels"]),
        entry("with_fitness", "with_fitness(experiment, fitness, **settings)",
              "A copy that scores the robots in another way, also as the reward of deep RL. fitness is your own function, which gets the "
              "world and returns the points of every robot, or the name of a building block with its settings.",
              """
import numpy as np
from pybotevolver.studio import with_fitness


def my_score(world):
    return 1.0 - world.collided       # a point in every step in which the robot touches nothing


scored = with_fitness(experiment, my_score)"""),
        entry("with_sensor", "with_sensor(experiment, sensor, values=1, **settings)",
              "A copy whose robots have one more sensor: your own function, which gets the world and returns what every robot reads, "
              "or the name of a building block with its settings.",
              """
from pybotevolver.studio import with_sensor

# how close the walls are in 8 directions, up to 1 metre away
seeing = with_sensor(experiment, "WallRaySensor", range=1, num_sensors=8, angle=45)"""),
    ]),
    dict(id="me", title="Programming a robot: me", about="A program for by_hand gets me, the robot that it drives.", items=[
        entry("me.sense", 'me.sense("light")',
              "What a sensor reads now. The names are light, robots, food, nest, walls, infrared, carrying and speed, "
              "or the name of a building block, if the robot has that sensor.",
              'others = me.sense("robots")', ["robots"]),
        entry("me.wheels", "me.wheels(left, right)", "The speed of the wheels, from -1 (full speed backwards) to 1. A robot that is told nothing stands still.",
              "me.wheels(1, 0.5)       # a curve to the right", ["wheels"]),
        entry("me.pick", "me.pick(on)", "True picks up food within reach and holds it. False lets go.", "me.pick(True)", ["pick"]),
        entry("me.motors", "me.motors(left, right)", "The vibration motors of a Kilobot, from 0 to 1.", "me.motors(1, 0.6)", ["motors"]),
        entry("me.say", "me.say(number)", "A Kilobot tells its neighbours a number from 0 to 1.", "me.say(0.5)", ["KilobotMessageActuator"]),
        entry("me.fly", "me.fly(forward, turn_left, climb)", "For flying robots, each from -1 to 1.", "me.fly(0.5, 0, 0.1)", ["fly"]),
        entry("me.memory", "me.memory", "A dict that this robot keeps for the whole trial.",
              'me.memory["steps"] = me.memory.get("steps", 0) + 1'),
        entry("me.time", "me.time", "Seconds since the start of the trial.", "if me.time < 5:\n    return       # wait for 5 seconds"),
        entry("me.number", "me.number", "Which robot this is, from 0.", "is_leader = me.number == 0"),
        entry("me.random", "me.random()", "A random number from 0 to 1. The same layout always gives the same ones.",
              "if me.random() < 0.1:\n    me.memory[\"turn\"] = me.random() - 0.5"),
    ]),
    dict(id="reading", title="What me.sense gives", about="A list with a number for each direction, from 0 (nothing there) to 1 (very close). For example light = me.sense(\"light\").", items=[
        entry("reading.front", ".front", "The strongest value in front."),
        entry("reading.left", ".left", "The strongest value on the left."),
        entry("reading.back", ".back", "The strongest value behind."),
        entry("reading.right", ".right", "The strongest value on the right."),
        entry("reading.strongest", ".strongest", "The strongest value of all. 0 means that nothing is in sight."),
    ]),
    dict(id="world", title="Your own score or sensor: world",
         about="Your function gets world after every step. Many trials run side by side, so arrays have a row for each of the E worlds "
               "and a column for each of the N robots. Return an array of that shape.", items=[
        entry("world.num_envs", "world.num_envs, world.num_robots", "How many worlds are simulated side by side, and how many robots are in each.",
              "points = np.zeros((world.num_envs, world.num_robots))"),
        entry("world.num_robots", "world.num_robots", "How many robots are in each world."),
        entry("world.robot_pos", "world.robot_pos", "Where the robots are, in metres from the middle: (E, N, 2).",
              "from_middle = np.linalg.norm(world.robot_pos, axis=-1)"),
        entry("world.robot_ori", "world.robot_ori", "Where the robots are heading, in radians: (E, N).", "heading = np.cos(world.robot_ori)"),
        entry("world.collided", "world.collided", "True for robots that touch a wall or another robot: (E, N).", "touching = world.collided.astype(float)"),
        entry("world.wheel", "world.wheel", "The speed of the left and right wheel in metres per second: (E, N, 2).",
              "speed = world.wheel.mean(axis=-1)", ["wheels"]),
        entry("world.light_pos", "world.light_pos", "Where the lights are: (E, lights, 2).",
              "to_light = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)", ["a light"]),
        entry("world.nest_pos", "world.nest_pos", "Where the nests are: (E, nests, 2).",
              "to_nest = np.linalg.norm(world.robot_pos - world.nest_pos[:, :1], axis=-1)", ["a nest"]),
        entry("world.nest_radius", "world.nest_radius", "How big the nests are, in metres: (E, nests).", "radius = world.nest_radius[:, :1]", ["a nest"]),
        entry("world.carrying", "world.carrying", "Which piece of food each robot carries, -1 for none: (E, N).", "has_food = world.carrying >= 0", ["some food"]),
        entry("world.prey_pos", "world.prey_pos", "Where the pieces of food are: (E, pieces, 2).",
              "to_food = np.linalg.norm(world.robot_pos[:, :, None] - world.prey_pos[:, None], axis=-1).min(axis=-1)", ["some food"]),
        entry("world.stats", 'world.stats["foraged"]', "What the environment counts, one number per world. foraged is the food delivered so far.",
              'delivered = world.stats["foraged"]', ["deliveries"]),
        entry("world.time", "world.time, world.steps", "The number of this step, and how many a trial has.", "late = world.time / world.steps"),
        entry("world.steps", "world.steps", "How many steps a trial has."),
        entry("world.dt", "world.dt", "How long a step lasts, in seconds.", "seconds = world.time * world.dt"),
        entry("world.width", "world.width, world.height", "The size of the arena in metres.", "closeness = 1 - np.linalg.norm(world.robot_pos, axis=-1) / world.width"),
        entry("world.height", "world.height", "The size of the arena in metres, from bottom to top."),
        entry("world.robot_radius", "world.robot_radius", "How big a robot is, in metres."),
        entry("world.robot_working", "world.robot_working", "False for robots that have broken down: (E, N)."),
        entry("world.robot_z", "world.robot_z", "How high the robots fly, in metres: (E, N).", "height = world.robot_z", ["fly"]),
    ]),
    dict(id="results", title="Results", about="What the functions return. Each has .plot(), which draws it with Matplotlib so that you can change the chart.", items=[
        entry("result.score", "train(...).score", "The last score of the learning curve. Use evaluate for a fairer one."),
        entry("result.history", "train(...).history", "A list with a dict for each generation or training round: iteration, steps (taken by all robots), seconds, score, mean, low, high.",
              'best = max(row["score"] for row in result.history)\nbest'),
        entry("result.best_genome", "train(...).best_genome", "The weights that evolution found. None after deep RL."),
        entry("result.experiment", "train(...).experiment", "The experiment with its trained robots."),
        entry("result.folder", "train(...).folder", "Where the files of a deep RL training are."),
        entry("replay.paths", "watch(...).paths", "Where the robots went, in metres: an array (moments, robots, 2).",
              "from pybotevolver.studio import watch\n\npaths = watch(result).paths\npaths[-1]       # where they ended"),
        entry("replay.score", "watch(...).score", "What the swarm got in that trial."),
        entry("scores.mean", "evaluate(...).mean, .sd, .scores", "The average, the standard deviation, and the score on each layout."),
    ]),
    dict(id="experiments", title="Experiments", about="An experiment is text, in the format of an experiment file.", items=[
        entry("parse_conf_string", 'parse_conf_string("""...""")', "Makes an experiment from text. The Experiment tool writes one for you."),
        entry("load_config", 'load_config("file.conf")', "Reads an experiment file, such as those in the folder examples."),
        entry("experiment.copy", "experiment.copy()", "A copy that you can change without changing the original.",
              'bigger = experiment.copy()\nbigger["--robots"].set("num_robots", 10)'),
        entry("experiment.set", 'experiment["--robots"].set(key, value)', "Changes a setting. The sections are in the text of the experiment."),
        entry("make_simulator", "make_simulator(experiment, seed=1, genome=None)", "The simulator itself, to take the steps of a trial yourself. seed can be a list with one layout for each world.",
              "from pybotevolver import make_simulator\n\nsim = make_simulator(result.experiment, seed=1, genome=result.best_genome)\nfor step in range(sim.steps):\n"
              "    sim.step()\nsim.world.robot_pos[0]       # where the robots are at the end"),
    ]),
]

BLOCKS = [("sensor", "Sensors", "sensors"), ("actuator", "Actuators", "actuators"), ("evaluation", "Scores", "evaluation"),
          ("environment", "Worlds", "environments"), ("robot", "Robots", "robots"), ("population", "Kinds of evolution", "evolution")]


def blocks() -> List[Dict[str, Any]]:
    """The classes that experiments are made of, with the first sentence of what the code says about them."""
    from ..registry import _REGISTRIES, _ensure_loaded
    _ensure_loaded()
    out = []
    for kind, title, page in BLOCKS:
        classes = {c.__name__: c for c in _REGISTRIES[kind].values() if c.__module__.startswith("pybotevolver.") and ".studio." not in c.__module__}
        items = []
        for n, c in sorted(classes.items()):
            text = " ".join(inspect.cleandoc(c.__doc__ or "").split("\n\n")[0].split()).replace("``", "")
            text = re.sub(r":\w+:`~?([^`]*)`", r"\1", text)
            items.append(dict(name=n, about=re.split(r"(?<=[.])\s", text)[0]))
        out.append(dict(title=title, link=f"{GITHUB}reference/{page}.md", items=items))
    return out


def catalogue() -> Dict[str, Any]:
    from .lab import SENSES
    return dict(sections=SECTIONS, blocks=blocks(), senses=SENSES)
