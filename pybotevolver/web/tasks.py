"""Tasks of the web app: the settings a visitor can change and the experiment they produce.

Every setting has a type and limits, and :func:`clean` rejects anything else. Visitors never
send experiment files, so they cannot load plugins or name files on the server.

To add a task, append it to :data:`TASKS` with a function that returns its sensors, its
environment and its evaluation; the page builds its form from the settings listed here.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from ..config import Config, parse_conf_string

DT = 0.1  # seconds per simulation step


def number(key, label, default, lo, hi, step=1, unit="", help=""):
    return dict(key=key, label=label, type="number", default=default, min=lo, max=hi, step=step, unit=unit, help=help)


def choice(key, label, default, options, help=""):
    return dict(key=key, label=label, type="choice", default=default, help=help,
                options=[dict(value=v, label=t) for v, t in options])


def extra(setting):
    """Folded away under "More settings" on the page."""
    return dict(setting, more=True)


def switch(key, label, default, help=""):
    return dict(key=key, label=label, type="switch", default=default, help=help)


# ------------------------------------------------------------------------------- settings
def _robots(n, lo=1):
    return number("robots", "Robots", n, lo, 20, help="How many robots share the arena.")


ARENA = extra(number("size", "Arena side", 4, 3, 7, 0.5, "m", help="The arena is a walled square."))
DURATION = extra(number("duration", "Trial length", 30, 10, 90, 5, "s",
                        help="How long each simulated trial lasts. Longer trials take longer to train."))
SPEED = extra(number("speed", "Top speed", 0.25, 0.05, 0.5, 0.05, "m/s", help="Fastest speed of each wheel."))
CONES = extra(choice("cones", "Sensor directions", 4, [(2, "2"), (4, "4"), (6, "6"), (8, "8")],
                     help="Each sensor splits the robot's surroundings into this many directions. "
                          "More give a sharper picture and a bigger network to train."))


def _cone(cls, sid, rng, p):
    return f"{cls}_{sid}=(classname={cls}, id={sid}, range={rng}, numbersensors={p['cones']}, angle={360 / p['cones']:g})"


def _light(p):
    sensors = [_cone("LightTypeSensor", 1, p["light_range"], p)]
    if p["see_robots"]:
        sensors.append(_cone("RobotSensor", 2, 1, p))
    env = f"classname=PhototaxisEnvironment, mindistance={0.3 * p['size']:g}"
    goal = "PhototaxisEvaluationFunction" if p["goal"] == "seek" else "PhotophobiaEvaluationFunction"
    return sensors, env, f"classname={goal}", None


def _gather(p):
    return ([_cone("RobotSensor", 1, p["robot_range"], p)], "classname=ScatteredEnvironment",
            "classname=AggregationEvaluationFunction, distance=2", None)


def _spread(p):
    sensors = [_cone("RobotSensor", 1, p["robot_range"], p)]
    if p["see_walls"]:
        sensors.append(f"WallRaySensor_2=(classname=WallRaySensor, id=2, range=1, numbersensors={p['cones']}, "
                       f"angle={360 / p['cones']:g}, numberofrays=3)")
    return (sensors, "classname=ScatteredEnvironment, startradius=0.5",
            f"classname=CoverageEvaluationFunction, radius={p['radius']}", None)


def _forage(p):
    sensors = ["PreyCarriedSensor_1=(classname=PreyCarriedSensor, id=1)", _cone("NestSensor", 2, p["size"], p),
               _cone("PreySensor", 3, p["prey_range"], p)]
    if p["see_robots"]:
        sensors.append(_cone("RobotSensor", 4, 0.5, p))
    env = (f"classname=RoundForageEnvironment, numberofpreys={p['prey']}, nestlimit={p['nest']}, "
           f"foragelimit={p['size'] / 2 - 0.2:g}, startspread={0.9 * p['nest']:g}")
    return sensors, env, "classname=ForagingEvaluationFunction", "GuidedForagingEvaluationFunction"


TASKS: List[Dict[str, Any]] = [
    dict(id="light", name="Find the light", build=_light, score="Light score", score_max=1, reward_scale=30,
         about="A lamp is placed at random. Each robot feels how bright it is in every direction and steers its two wheels.",
         scoring="How much of its starting distance to the lamp each robot has covered, averaged over the trial. "
                 "Touching a wall or another robot costs points. When avoiding the lamp, distance from it scores instead.",
         ideas=["Train with 5 robots, then test the same controller with 15. What goes wrong around the lamp?",
                "Turn off \u201cSense each other\u201d and train again. Do collisions get worse?",
                "Switch the goal to avoiding the light and find where the robots hide."],
         params=[choice("goal", "Goal", "seek", [("seek", "Reach the light"), ("avoid", "Avoid the light")]),
                 _robots(5), ARENA, DURATION, SPEED,
                 number("light_range", "Light sensor range", 5, 1, 10, 0.5, "m",
                        help="Beyond this distance the robots cannot see the lamp and have to search for it."),
                 CONES, switch("see_robots", "Sense each other", True, help="Adds a 1 m range sensor for other robots.")]),
    dict(id="gather", name="Gather together", build=_gather, score="Closeness", score_max=1, reward_scale=30,
         about="Robots start scattered and can only sense each other. Nobody is told where to meet.",
         scoring="How close each robot is to the others, averaged over the trial. 1 would mean everybody touching "
                 "everybody all the time.",
         ideas=["Cut the robot sensor range to 1 m. Does the swarm split into several clusters?",
                "Train with 8 robots, then test with 20. Does the rule still work?",
                "Compare a network with memory to one without it."],
         params=[_robots(8, 2), ARENA, DURATION, SPEED,
                 number("robot_range", "Robot sensor range", 4, 0.5, 8, 0.5, "m",
                        help="How far away a robot can sense another one."), CONES]),
    dict(id="spread", name="Spread out", build=_spread, score="Coverage", score_max=1, reward_scale=30,
         about="Robots start bunched up. Each one watches a circle of floor around it, and the swarm should watch as much of the arena as it can.",
         scoring="Floor being watched, divided by the most this swarm could watch, averaged over the trial. "
                 "Overlapping circles count once.",
         ideas=["Watch where the robots settle. Is there a pattern?",
                "Test the trained controller with twice as many robots.",
                "Turn off the wall sensor. Which robots suffer?"],
         params=[_robots(8, 2), ARENA, DURATION, SPEED,
                 number("radius", "Watched radius", 0.6, 0.3, 1.2, 0.1, "m", help="Radius of floor each robot watches."),
                 number("robot_range", "Robot sensor range", 1.5, 0.5, 6, 0.5, "m",
                        help="How far away a robot can sense another one."), CONES,
                 switch("see_walls", "Sense walls", True, help="Adds a 1 m range sensor for walls.")]),
    dict(id="forage", name="Collect food", build=_forage, score="Items delivered", score_max=None, reward_scale=20,
         about="Food lies around a nest. Robots have to find an item, pick it up, carry it home and drop it, again and again.",
         scoring="Number of items the whole swarm brings to the nest in one trial. Each delivered item reappears elsewhere.",
         ideas=["This is the hardest task here. Compare how evolution and deep RL get their first delivery.",
                "Shorten the food sensor to 0.5 m. How do the robots search?",
                "Test with more and more robots. When does adding robots stop helping?"],
         params=[_robots(5), number("prey", "Food items", 15, 1, 40), ARENA, dict(DURATION, default=60), SPEED,
                 extra(number("nest", "Nest radius", 0.4, 0.2, 0.8, 0.1, "m")),
                 number("prey_range", "Food sensor range", 1.5, 0.5, 5, 0.5, "m",
                        help="How far away a robot can sense food."), CONES,
                 switch("see_robots", "Sense each other", True, help="Adds a 0.5 m range sensor for other robots.")]),
]

SHARED = [
    choice("controllers", "Controllers", 1, [(1, "One for all robots"), (2, "Two, half the robots each")],
           help="With two, the swarm has two kinds of robots that can specialise. There is twice as much to learn."),
    extra(number("seed", "Random seed", 1, 1, 9999, help="Where all the random numbers come from. "
                                                          "Change it and train again to see how much luck matters.")),
]

METHODS: List[Dict[str, Any]] = [
    dict(id="evolution", name="Evolution",
         about="Starts from a population of random neural networks. Each one drives the swarm for a few trials. "
               "The best are copied with small random changes, and the cycle repeats.",
         params=[
             number("population", "Population", 60, 10, 200, 10, help="Networks tested in every generation."),
             number("generations", "Generations", 30, 5, 200, 5, help="How many times selection and mutation repeat."),
             number("samples", "Trials per network", 4, 1, 10,
                    help="Each network is scored on this many random layouts. With only one, lucky networks win."),
             number("mutation", "Mutation rate", 0.1, 0.01, 0.5, 0.01,
                    help="Chance that each connection weight changes when a network is copied."),
             extra(choice("selection", "Selection", "best",
                          [("best", "Copy the best 5"), ("tournament", "Tournaments with crossover")],
                          help="\u201cCopy the best\u201d mutates the top five. Tournaments pick parents in random "
                               "contests and mix pairs of them.")),
             choice("network", "Network", "ctrnn", [("ctrnn", "Recurrent (has memory)"), ("mlp", "Feed-forward"),
                                                    ("perceptron", "No hidden layer")],
                    help="A recurrent network remembers what it sensed a moment ago. The others only react."),
             extra(number("hidden", "Hidden neurons", 5, 1, 20, help="Not used when there is no hidden layer.")),
         ]),
    dict(id="rl", name="Deep RL",
         about="One neural network tries slightly random actions and gets a reward after every step. "
               "The PPO algorithm makes the actions that turned out better than expected more likely.",
         params=[
             number("experience", "Experience", 800, 100, 5000, 100, "thousand steps",
                    help="Total steps the robots take during training, counting every robot."),
             choice("learning_rate", "Learning rate", 0.003, [(0.0003, "0.0003, careful"), (0.001, "0.001"),
                                                              (0.003, "0.003, fast"), (0.01, "0.01, reckless")],
                    help="Size of each change to the network. Too small is slow, too big is unstable."),
             choice("horizon", "Looks ahead", 0.99, [(0.9, "1 s"), (0.97, "3 s"), (0.99, "10 s"), (0.997, "33 s")],
                    help="How far into the future rewards still matter (the discount factor, gamma)."),
             choice("exploration", "Exploration", -0.5, [(-1.5, "Low"), (-0.5, "Medium"), (0.0, "High")],
                    help="How random the actions are at the start of training."),
             extra(number("hidden", "Neurons per layer", 64, 8, 128, 8,
                          help="The network has two hidden layers of this size.")),
         ]),
]


def _find(items, key, what):
    for t in items:
        if t["id"] == key:
            return t
    raise ValueError(f"Unknown {what}")


def task(key: str) -> Dict[str, Any]:
    return _find(TASKS, key, "task")


def method(key: str) -> Dict[str, Any]:
    return _find(METHODS, key, "training method")


def catalogue() -> Dict[str, Any]:
    """Everything the page needs to build its forms."""
    return dict(tasks=[{k: v for k, v in t.items() if k not in ("build", "reward_scale")} for t in TASKS],
                methods=METHODS, shared=SHARED)


def clean(params: List[Dict[str, Any]], values: Any) -> Dict[str, Any]:
    """Values for ``params``, with defaults for the missing ones. Raises ValueError for anything
    that is not one of the allowed values."""
    if values is None:
        values = {}
    if not isinstance(values, Mapping):
        raise ValueError("Settings must be an object")
    out: Dict[str, Any] = {}
    for p in params:
        v = values.get(p["key"], p["default"])
        if p["type"] == "switch":
            if not isinstance(v, bool):
                raise ValueError(f"{p['label']} must be on or off")
        elif p["type"] == "choice":
            allowed = [o["value"] for o in p["options"]]
            if isinstance(v, bool) or not isinstance(v, (str, int, float)) or v not in allowed:
                raise ValueError(f"{p['label']} must be one of the options")
            v = allowed[allowed.index(v)]
        else:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not p["min"] <= v <= p["max"]:
                raise ValueError(f"{p['label']} must be between {p['min']} and {p['max']}")
            v = int(round(v)) if isinstance(p["step"], int) else round(float(v), 4)
        out[p["key"]] = v
    return out


def clean_setup(data: Any) -> Dict[str, Any]:
    """A full, valid setup from what the page sent."""
    if not isinstance(data, Mapping):
        raise ValueError("Expected a setup")
    t, m = task(data.get("task")), method(data.get("method", "evolution"))
    return dict(task=t["id"], method=m["id"], world=clean(t["params"], data.get("world")),
                shared=clean(SHARED, data.get("shared")), training=clean(m["params"], data.get("training")))


# ------------------------------------------------------------------------------- experiment
NETWORKS = {"ctrnn": "CTRNNMultilayer", "mlp": "MultilayerPerceptron", "perceptron": "Perceptron"}


def build_config(setup: Dict[str, Any], output: str = "", workers: int = 1) -> Config:
    """The PyBotEvolver experiment of a setup returned by :func:`clean_setup`."""
    t, w, s, m = task(setup["task"]), setup["world"], setup["shared"], setup["training"]
    sensors, env, evaluation, reward = t["build"](w)
    steps = int(round(w["duration"] / DT))
    actuators = [f"TwoWheelActuator_1=(classname=TwoWheelActuator, id=1, maxspeed={w['speed']})"]
    if t["id"] == "forage":
        actuators.append("PreyPickerActuator_2=(classname=PreyPickerActuator, id=2)")
    evolving = setup["method"] == "evolution"
    if evolving:
        net = f"classname={NETWORKS[m['network']]}, hiddennodes={m['hidden']}"
        policy = f"policy=(classname=NetworkPolicy, network=({net}))"
    else:
        r = f"classname={reward}" if reward else evaluation
        policy = f"policy=(classname=TorchPolicy), reward=({r}, scale={t['reward_scale']})"
    if s["controllers"] == 2:
        body = f"network=(inputs=auto, outputs=auto), groups=(a=(robots=even, {policy}), b=(robots=odd, {policy}))"
        controller = f"classname=PolicyController, {body}"
    elif evolving:
        controller = f"classname=NeuralNetworkController, network=({net}, inputs=auto, outputs=auto)"
    else:
        controller = f"classname=PolicyController, network=(inputs=auto, outputs=auto), {policy}"
    lines = [
        "--robots classname=DifferentialDriveRobot, numberofrobots=%d, sensors=(%s), actuators=(%s)"
        % (w["robots"], ", ".join(sensors), ", ".join(actuators)),
        f"--controllers {controller}",
        f"--environment {env}, arena=1, width={w['size']}, height={w['size']}, steps={steps}",
        f"--evaluation {evaluation}",
        f"--random-seed {s['seed']}",
    ]
    if output:
        lines.insert(0, f"--output {output}")
    if evolving:
        kind = "MuLambdaPopulation" if m["selection"] == "best" else "SimpleGAPopulation"
        lines += [f"--population classname={kind}, size={m['population']}, generations={m['generations']}, "
                  f"samples={m['samples']}, mutationrate={m['mutation']}",
                  "--evolution classname=GenerationalEvolution",
                  f"--executor classname=ParallelTaskExecutor, workers={workers}"]
    else:
        worlds = rl_worlds(w["robots"])
        experience = max(m["experience"] * 1000, 2 * steps * worlds * w["robots"])  # at least two episodes
        lines.append(f"--rl trainer=multigroup, timesteps={experience}, worlds={worlds}, "
                     f"hidden={m['hidden']};{m['hidden']}, learningrate={m['learning_rate']}, gamma={m['horizon']}, "
                     f"ppo=(n_steps=100, batch_size={max(256, worlds * w['robots'] * 20)}, log_std={m['exploration']})")
    return parse_conf_string("\n".join(lines))


def rl_worlds(robots: int) -> int:
    """Worlds simulated side by side: about 120 learning robots in total."""
    return max(6, min(64, round(120 / robots)))
