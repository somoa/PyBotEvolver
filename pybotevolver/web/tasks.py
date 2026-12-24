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


def only(setting, **when):
    """Shown on the page only while other settings have one of these values: ``selection=("best", "neat")``."""
    return dict(setting, when={k: list(v) for k, v in when.items()})


def switch(key, label, default, help=""):
    return dict(key=key, label=label, type="switch", default=default, help=help)


# ------------------------------------------------------------------------------- robots
# size, duration: (default, smallest, largest, step) of the arena side and the trial, which have to
# suit how big and fast the robot is. "speed" is None when the visitor can choose it.
ROBOTS: List[Dict[str, Any]] = [
    dict(id="basic", name="Simple robot", classname="DifferentialDriveRobot", radius=0.05, speed=None,
         size=(4, 3, 7, 0.5), duration=(30, 10, 90, 5), many=8,
         about="An idealised two-wheeled robot, 10 cm wide. You choose its speed and sensors."),
    dict(id="thymio2", name="Thymio 2", classname="Thymio2Robot", radius=0.055, speed=0.166,
         size=(2, 1.5, 4, 0.5), duration=(30, 10, 90, 5), many=6, proximity="ThymioProximitySensor", near="14 cm",
         about="The classroom robot: 11 cm wide, up to 16.6 cm/s. It turns about wheels behind its centre and has "
               "seven infrared sensors. Its other sensors here are add-ons that a real Thymio does not have."),
    dict(id="epuck2", name="e-puck2", classname="EPuck2Robot", radius=0.035, speed=0.154,
         size=(1.5, 1, 3, 0.5), duration=(30, 10, 90, 5), many=8, proximity="EPuckProximitySensor", near="6 cm",
         about="The research robot: 7 cm wide, up to 15.4 cm/s, with eight infrared sensors all around. "
               "Its other sensors here are add-ons that a real e-puck2 does not have."),
    dict(id="kilobot", name="Kilobot", classname="KilobotRobot", radius=0.0165, speed=0.01,
         size=(0.8, 0.5, 1.5, 0.1), duration=(100, 40, 200, 10), many=10,
         about="A 3 cm robot made for huge swarms. It shuffles at 1 cm/s, cannot reverse, and never knows directions: "
               "only how bright it is and how far the closest robot is, within 10 cm."),
    dict(id="crazyflie", name="Crazyflie", classname="CrazyflieRobot", radius=0.07, speed=1.0, flies=True,
         size=(6, 4, 8, 1), duration=(30, 10, 60, 5), many=3,
         about="A palm-sized quadcopter, simulated with its motors and flight controller. It tilts to speed up, "
               "needs time to brake, and has its own tasks, because it can go over things."),
]
BASIC = ROBOTS[0]


# ------------------------------------------------------------------------------- settings
def _robots(n, lo=1):
    return number("robots", "Robots", n, lo, 20, help="How many robots share the arena.")


def _body(r, seconds=None, size=("Arena side", "The arena is a walled square.")):
    """Settings every task has, with limits that suit the robot."""
    default, lo, hi, step = r["duration"]
    out = [extra(number("size", size[0], *r["size"], "m", help=size[1])),
           extra(number("duration", "Trial length", seconds or default, lo, hi, step, "s",
                        help="How long each simulated trial lasts. Longer trials take longer to train."))]
    if r["speed"] is None:
        out.append(extra(number("speed", "Top speed", 0.25, 0.05, 0.5, 0.05, "m/s", help="Fastest speed of each wheel.")))
    if r["id"] not in ("kilobot", "crazyflie"):
        out.append(extra(choice("cones", "Sensor directions", 4, [(2, "2"), (4, "4"), (6, "6"), (8, "8")],
                                help="Each sensor splits the robot's surroundings into this many directions. "
                                     "More give a sharper picture and a bigger network to train.")))
    return out


def _reach(r, label, default, help):
    """A sensor range, given as a share of the arena side: (default, smallest, largest)."""
    side = r["size"][0]
    step = 0.5 if side > 2 else 0.1
    d, lo, hi = (max(step, round(x * side / step) * step) for x in default)
    return number(label[0], label[1], round(d, 2), round(lo, 2), round(hi, 2), step, "m", help=help)


def _near(r, what, reach):
    """The switch for the short-range sensors."""
    if r["id"] == "kilobot":
        return switch("talk", "Talk to neighbours", True,
                      help="Each robot broadcasts one number to the robots within 10 cm. Training decides what it means.")
    if "proximity" in r:
        return switch("proximity", "Infrared sensors", True,
                      help=f"The robot's own sensors. They see walls, robots and food up to {r['near']} away.")
    key, label, thing = ("see_walls", "Sense walls", "walls") if what == "walls" else ("see_robots", "Sense each other", "other robots")
    return switch(key, label, True, help=f"Adds a {reach} range sensor for {thing}.")


def _cone(cls, sid, rng, p):
    return f"{cls}_{sid}=(classname={cls}, id={sid}, range={rng}, numbersensors={p['cones']}, angle={360 / p['cones']:g})"


def _own(r, p):
    """The robot's own short-range sensors, when they are on."""
    if r["id"] == "kilobot":
        return [f"KilobotNeighborSensor_9=(classname=KilobotNeighborSensor, id=9, messagevalues={int(p['talk'])})"]
    if p.get("proximity"):
        return [f"{r['proximity']}_9=(classname={r['proximity']}, id=9)"]
    return []


def _start_radius(r, p):
    """Radius of the crowd the robots start in: small, but with room for all of them."""
    return max(p["size"] / 8, 1.6 * r["radius"] * p["robots"] ** 0.5)


def _light(r, p):
    size = p["size"]
    if r["id"] == "kilobot":
        sensors = [f"KilobotLightSensor_1=(classname=KilobotLightSensor, id=1, range={1.25 * size:g}, change=1)"]
    else:
        sensors = [_cone("LightTypeSensor", 1, p["light_range"], p)]
    if p.get("see_robots"):
        sensors.append(_cone("RobotSensor", 2, 1, p))
    env = f"classname=PhototaxisEnvironment, mindistance={0.3 * size:g}, margin={0.075 * size:g}, lightradius={0.025 * size:g}"
    goal = "PhototaxisEvaluationFunction" if p["goal"] == "seek" else "PhotophobiaEvaluationFunction"
    # Kilobots crowd around the lamp and push each other, as real ones do
    return sensors, env, f"classname={goal}" + (", wallpenalty=0" if r["id"] == "kilobot" else ""), None


def _gather(r, p):
    return ([_cone("RobotSensor", 1, p["robot_range"], p)], f"classname=ScatteredEnvironment, margin={0.075 * p['size']:g}",
            f"classname=AggregationEvaluationFunction, distance={p['size'] / 2:g}", None)


def _spread(r, p):
    sensors = [] if r["id"] == "kilobot" else [_cone("RobotSensor", 1, p["robot_range"], p)]
    if p.get("see_walls"):
        sensors.append(f"WallRaySensor_2=(classname=WallRaySensor, id=2, range=1, numbersensors={p['cones']}, "
                       f"angle={360 / p['cones']:g}, numberofrays=3)")
    return (sensors, f"classname=ScatteredEnvironment, startradius={_start_radius(r, p):g}",
            f"classname=CoverageEvaluationFunction, radius={p['radius']}, cell={p['size'] / 20:g}", None)


def _forage(r, p):
    sensors = ["PreyCarriedSensor_1=(classname=PreyCarriedSensor, id=1)", _cone("NestSensor", 2, p["size"], p),
               _cone("PreySensor", 3, p["prey_range"], p)]
    if p.get("see_robots"):
        sensors.append(_cone("RobotSensor", 4, 0.5, p))
    env = (f"classname=RoundForageEnvironment, numberofpreys={p['prey']}, nestlimit={p['nest']}, "
           f"foragelimit={0.45 * p['size']:g}, startspread={0.9 * p['nest']:g}")
    return sensors, env, "classname=ForagingEvaluationFunction", "GuidedForagingEvaluationFunction"


def _light_params(r):
    out = [choice("goal", "Goal", "seek", [("seek", "Reach the light"), ("avoid", "Avoid the light")]),
           _robots(r["many"] if r["id"] == "kilobot" else 5 if r is BASIC else 4)]
    if r["id"] != "kilobot":
        out.append(_reach(r, ("light_range", "Light sensor range"), (1.25, 0.25, 2.5),
                          "Beyond this distance the robots cannot see the lamp and have to search for it."))
    return out + [_near(r, "robots", "1 m")] + _body(r)


SENSE = "How far away a robot can sense another one."


def _gather_params(r):
    out = [_robots(r["many"], 2), _reach(r, ("robot_range", "Robot sensor range"), (1, 0.125, 2), SENSE)]
    if r is not BASIC:
        out.append(_near(r, "robots", ""))
    return out + _body(r)


def _spread_params(r):
    side = r["size"][0]
    step = 0.1 if side > 2 else 0.05 if side > 1 else 0.01
    default, lo, hi = (round(round(x * side / step) * step, 2) for x in (0.15, 0.075, 0.3))
    out = [_robots(r["many"], 2),
           number("radius", "Watched radius", default, lo, hi, step, "m", help="Radius of floor each robot watches.")]
    if r["id"] != "kilobot":
        out.append(_reach(r, ("robot_range", "Robot sensor range"), (0.375, 0.125, 1.5), SENSE))
    return out + [_near(r, "walls", "1 m")] + _body(r)


def _forage_params(r):
    small = r is not BASIC
    return [_robots(4 if small else 5), number("prey", "Food items", 10 if small else 15, 1, 40),
            _reach(r, ("prey_range", "Food sensor range"), (0.375, 0.125, 1.25), "How far away a robot can sense food."),
            _near(r, "robots", "0.5 m"),
            extra(number("nest", "Nest radius", 0.25 if small else 0.4, 0.15 if small else 0.2, 0.4 if small else 0.8,
                         0.05 if small else 0.1, "m"))] + _body(r, 60)


# ---- flying
def _flying(p, sensors, sid):
    """The Crazyflie's own sensors, after the task's."""
    sensors.append(f"CrazyflieVelocitySensor_{sid}=(classname=CrazyflieVelocitySensor, id={sid})")
    if p["ranger"]:
        sensors.append(f"CrazyflieRangerSensor_{sid + 1}=(classname=CrazyflieRangerSensor, id={sid + 1})")
    return sensors


def _ball(cls, sid, rng):
    """Cones all around the robot: below, level and above, in four directions."""
    return f"{cls}_{sid}=(classname={cls}, id={sid}, range={rng:g}, numbersensors=4, angle=100, elevations=(-50,0,50))"


def _cross(r, p):
    env = f"classname=Navigation3DEnvironment, length={p['size']}, ceiling=3, numberofobstacles={p['obstacles']}"
    return _flying(p, [_ball("NestSensor", 1, 1.6 * p["size"])], 2), env, "classname=Navigation3DEvaluationFunction", None


def _hover(r, p):
    sensors = ["PreyCarriedSensor_1=(classname=PreyCarriedSensor, id=1)", _ball("NestSensor", 2, p["size"]),
               _ball("PreySensor", 3, p["prey_range"])]
    env = (f"classname=AerialForageEnvironment, numberofpreys={p['prey']}, nestlimit={p['nest']}, "
           f"foragelimit={p['size'] / 2 - 0.5:g}, ceiling=3, numberofobstacles={p['obstacles']}")
    return _flying(p, sensors, 4), env, "classname=ForagingEvaluationFunction", "GuidedForagingEvaluationFunction"


def _flight_params(r, size, seconds=None):
    return [switch("ranger", "Distance sensors", True,
                   help="The robot's six laser sensors: front, back, left, right, up and down. They see 4 m far."),
            extra(switch("downwash", "Air pushes down", False,
                         help="The air from the rotors pushes down any robot that flies below another."))
            ] + _body(r, seconds, size)


def _cross_params(r):
    return [number("robots", "Robots", r["many"], 1, 10, help="How many robots fly together."),
            number("obstacles", "Obstacles", 12, 0, 30, help="Balls floating between the start and the target.")
            ] + _flight_params(r, ("Course length", "From the start side to the target side."))


def _hover_params(r):
    return [number("robots", "Robots", r["many"], 1, 10, help="How many robots fly together."),
            number("prey", "Food items", 25, 1, 40),
            number("prey_range", "Food sensor range", 2, 0.5, 5, 0.5, "m", help="How far away a robot can sense food."),
            number("obstacles", "Obstacles", 0, 0, 20, help="Balls floating among the food."),
            extra(number("nest", "Nest radius", 0.6, 0.3, 1, 0.1, "m"))
            ] + _flight_params(r, ("Arena width", "The arena is round, with a ceiling at 3 m."), 40)


GROUND = [r["id"] for r in ROBOTS if not r.get("flies")]
# a Kilobot hears others only within 10 cm, too little to gather from afar, and cannot carry anything
WHEELED = [r for r in GROUND if r != "kilobot"]
# traits: the two behaviour features (see evolution/behaviour.py) that make up a task's behaviour map
SPEED = dict(feature="speed", label="speed", low="slow", high="fast")
TURNING = dict(feature="turning", label="turning", low="straight", high="turning a lot")
EXPLORED = dict(feature="explored", label="floor visited", low="staying around", high="visiting everything")
HEIGHT = dict(feature="height", label="height", low="flying low", high="flying high")
TASKS: List[Dict[str, Any]] = [
    dict(id="light", name="Find the light", build=_light, traits=[SPEED, TURNING], score="Light score", score_max=1, reward_scale=30,
         about="A lamp is placed at random. Each robot feels how bright it is and steers towards it, or away from it.",
         scoring="How much of its starting distance to the lamp each robot has covered, averaged over the trial. "
                 "Touching a wall or another robot costs points. When avoiding the lamp, distance from it scores instead.",
         ideas=["Train with 5 robots, then test the same controller with 15. What goes wrong around the lamp?",
                "Switch off what the robots sense of each other and train again. Do collisions get worse?",
                "Switch the goal to avoiding the light and find where the robots hide."],
         params=_light_params, robots=GROUND),
    dict(id="gather", name="Gather together", build=_gather, traits=[SPEED, TURNING], score="Closeness", score_max=1, reward_scale=30,
         about="Robots start scattered and can only sense each other. Nobody is told where to meet.",
         scoring="How close each robot is to the others, averaged over the trial. 1 would mean everybody touching "
                 "everybody all the time.",
         ideas=["Make the arena bigger. Does the swarm split into several clusters?",
                "Test the trained controller with 20 robots. Does the rule still work?",
                "Compare a network with memory to one without it."],
         params=_gather_params, robots=WHEELED),
    dict(id="spread", name="Spread out", build=_spread, traits=[SPEED, TURNING], score="Coverage", score_max=1, reward_scale=30,
         about="Robots start bunched up. Each one watches a circle of floor around it, and the swarm should watch as much of the arena as it can.",
         scoring="Floor being watched, divided by the most this swarm could watch, averaged over the trial. "
                 "Overlapping circles count once.",
         ideas=["Watch where the robots settle. Is there a pattern?",
                "Test the trained controller with twice as many robots.",
                "Make every robot watch a bigger circle, then train again. Do they keep further apart?"],
         params=_spread_params, robots=GROUND),
    dict(id="forage", name="Collect food", build=_forage, traits=[SPEED, EXPLORED], score="Items delivered", score_max=None, reward_scale=20,
         about="Food lies around a nest. Robots have to find an item, pick it up, carry it home and drop it, again and again.",
         scoring="Number of items the whole swarm brings to the nest in one trial. Each delivered item reappears elsewhere.",
         ideas=["This is the hardest task here. Compare how evolution and deep RL get their first delivery.",
                "Shorten the food sensor. How do the robots search?",
                "Test with more and more robots. When does adding robots stop helping?"],
         params=_forage_params, robots=WHEELED),
    dict(id="cross", name="Cross the obstacles", build=_cross, traits=[SPEED, HEIGHT], score="Flight score", score_max=2, reward_scale=30,
         about="Balls float between the robots and a green target. Each robot senses where the target is, how fast it "
               "flies and how close things are, and has to get there without touching anything.",
         scoring="How much of the way to the target each robot has covered, plus 1 while it is inside the target, "
                 "averaged over the trial. Touching anything costs points.",
         ideas=["Watch the side view. Do the robots fly over the balls, under them or between them?",
                "Switch off the distance sensors and train again. How often do the robots touch something?",
                "Test the trained controller with 10 robots. Do they get in each other's way at the target?"],
         params=_cross_params, robots=["crazyflie"]),
    dict(id="hover", name="Collect floating food", build=_hover, traits=[SPEED, HEIGHT], score="Items delivered", score_max=None, reward_scale=20,
         about="Food floats in the air around a nest. Robots have to fly to an item, pick it up, carry it into the nest "
               "and drop it, again and again.",
         scoring="Number of items the whole swarm brings to the nest in one trial. Each delivered item reappears elsewhere.",
         ideas=["Look inside a robot while it brakes. When does it start to slow down?",
                "Add obstacles. Does the trained controller cope, or does it have to be trained again?",
                "Switch on \u201cAir pushes down\u201d under More settings. Do the robots avoid flying above each other?"],
         params=_hover_params, robots=["crazyflie"]),
]

# suggested for every task
FAILURE_IDEA = "Let one robot stop halfway, then two, and test each time. Does the rest of the swarm make up for it?"

SHARED = [
    choice("controllers", "Controllers", 1, [(1, "One for all robots"), (2, "Two, half the robots each")],
           help="With two, the swarm has two kinds of robots that can specialise. There is twice as much to learn."),
    extra(number("seed", "Random seed", 1, 1, 9999, help="Where all the random numbers come from. "
                                                          "Change it and train again to see how much luck matters.")),
]

FIXED_SHAPE = ("best", "tournament", "cma", "novelty", "map")      # all but NEAT
MUTATING = ("best", "tournament", "neat", "novelty", "map")         # all but CMA-ES
METHODS: List[Dict[str, Any]] = [
    dict(id="evolution", name="Evolution",
         about="Starts from a population of random neural networks. Each one drives the swarm for a few trials. "
               "The best are copied with small random changes, and the cycle repeats.",
         params=[
             number("population", "Population", 60, 10, 200, 10, help="Networks tested in every generation."),
             number("generations", "Generations", 30, 5, 200, 5, help="How many times selection and mutation repeat."),
             number("samples", "Trials per network", 4, 1, 10,
                    help="Each network is scored on this many random layouts. With only one, lucky networks win."),
             dict(choice("selection", "Algorithm", "best",
                         [("best", "Copy the best 5"), ("tournament", "Copy winners of tournaments, mixed in pairs"),
                          ("cma", "Learn how to mutate (CMA-ES)"), ("neat", "Grow the network too (NEAT)"),
                          ("novelty", "Copy good or unusual ones (novelty search)"),
                          ("map", "Copy the best of every behaviour (MAP-Elites)")],
                         help="CMA-ES copies nobody: it moves a cloud of networks towards the best ones, and learns which "
                              "weights to change together and how much. It prefers small populations and many generations. "
                              "NEAT starts with no hidden neurons and adds neurons and connections. Novelty search also "
                              "copies networks that behave unlike the others. MAP-Elites keeps the best network for each "
                              "way of behaving, so you get many different solutions."),
                  suits=dict(cma=dict(population=20, generations=90))),   # the page sets these when it is chosen
             only(number("mutation", "Mutation rate", 0.1, 0.01, 0.5, 0.01,
                         help="Chance that each connection weight changes when a network is copied."), selection=MUTATING),
             only(choice("growth", "Growth", 1, [(0.5, "Slow"), (1, "Medium"), (2, "Fast")],
                         help="How often a copy gets a new neuron or a new connection. The drawing of the network shows the "
                              "result."), selection=("neat",)),
             only(choice("network", "Network", "ctrnn", [("ctrnn", "Recurrent (has memory)"), ("mlp", "Feed-forward"),
                                                         ("perceptron", "No hidden layer")],
                         help="A recurrent network remembers what it sensed a moment ago. The others only react."),
                  selection=FIXED_SHAPE),
             only(extra(number("hidden", "Hidden neurons", 5, 1, 20)), selection=FIXED_SHAPE, network=("ctrnn", "mlp")),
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


def robot(key: str) -> Dict[str, Any]:
    return _find(ROBOTS, key, "robot")


def params(t: Dict[str, Any], r: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The settings of a task for one robot."""
    if r["id"] not in t["robots"]:
        raise ValueError(f"The {r['name']} cannot do this task")
    return t["params"](r)


def method(key: str) -> Dict[str, Any]:
    return _find(METHODS, key, "training method")


def catalogue() -> Dict[str, Any]:
    """Everything the page needs to build its forms."""
    return dict(tasks=[dict({k: t[k] for k in ("id", "name", "score", "score_max", "about", "scoring", "traits")},
                            ideas=t["ideas"] + [FAILURE_IDEA],
                            params={r: params(t, robot(r)) for r in t["robots"]}) for t in TASKS],
                robots=[{k: r[k] for k in ("id", "name", "about")} for r in ROBOTS],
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
    r = robot(data.get("robot", "basic"))
    if "robot" not in data and r["id"] not in t["robots"]:
        r = robot(t["robots"][0])
    return dict(task=t["id"], robot=r["id"], method=m["id"], world=clean(params(t, r), data.get("world")),
                shared=clean(SHARED, data.get("shared")), training=clean(m["params"], data.get("training")))


def default_name(setup: Dict[str, Any]) -> str:
    names = dict(novelty="Novelty search", map="MAP-Elites", cma="CMA-ES", neat="NEAT")
    parts = [task(setup["task"])["name"], names.get(setup["training"].get("selection")) or method(setup["method"])["name"]]
    if setup["robot"] != BASIC["id"]:
        parts.insert(1, robot(setup["robot"])["name"])
    return ", ".join(parts)


# ------------------------------------------------------------------------------- experiment
POPULATIONS = {"best": "MuLambdaPopulation", "tournament": "SimpleGAPopulation",
               "novelty": "NoveltySearchPopulation", "map": "MapElitesPopulation",
               "cma": "CMAESPopulation", "neat": "NEATPopulation"}
NETWORKS = {"ctrnn": "CTRNNMultilayer", "mlp": "MultilayerPerceptron", "perceptron": "Perceptron"}


def build_config(setup: Dict[str, Any], output: str = "", workers: int = 1) -> Config:
    """The PyBotEvolver experiment of a setup returned by :func:`clean_setup`."""
    t, w, s, m = task(setup["task"]), setup["world"], setup["shared"], setup["training"]
    r = robot(setup["robot"])
    sensors, env, evaluation, reward = t["build"](r, w)
    sensors += _own(r, w)
    steps = int(round(w["duration"] / DT))
    walls = f", arena=1, width={w['size']}, height={w['size']}"
    if r.get("flies"):
        walls = ""
        actuators = ["MultirotorActuator_1=(classname=MultirotorActuator, id=1)"]
    elif r["id"] == "kilobot":
        actuators = ["KilobotMotorActuator_1=(classname=KilobotMotorActuator, id=1)"]
        if w["talk"]:
            actuators.append("KilobotMessageActuator_3=(classname=KilobotMessageActuator, id=3, values=1)")
    else:
        actuators = [f"TwoWheelActuator_1=(classname=TwoWheelActuator, id=1, maxspeed={r['speed'] or w['speed']})"]
    if "prey" in w:
        # without stoprobot=0, a robot that always tries to pick something up never moves
        reach = 0.2 if r.get("flies") else 0.1
        actuators.append(f"PreyPickerActuator_2=(classname=PreyPickerActuator, id=2, stoprobot=0, maxpickdistance={reach})")
    evolving = setup["method"] == "evolution"
    if evolving:
        growing = m["selection"] == "neat"
        net = "classname=GraphNetwork, hiddennodes=10" if growing else f"classname={NETWORKS[m['network']]}, hiddennodes={m['hidden']}"
        policy = f"policy=(classname=NetworkPolicy, network=({net}))"
    else:
        score = f"classname={reward}" if reward else evaluation
        policy = f"policy=(classname=TorchPolicy), reward=({score}, scale={t['reward_scale']})"
    if s["controllers"] == 2:
        body = f"network=(inputs=auto, outputs=auto), groups=(a=(robots=even, {policy}), b=(robots=odd, {policy}))"
        controller = f"classname=PolicyController, {body}"
    elif evolving:
        controller = f"classname=NeuralNetworkController, network=({net}, inputs=auto, outputs=auto)"
    else:
        controller = f"classname=PolicyController, network=(inputs=auto, outputs=auto), {policy}"
    lines = [
        "--robots classname=%s, numberofrobots=%d%s, sensors=(%s), actuators=(%s)"
        % (r["classname"], w["robots"], ", downwash=1" if w.get("downwash") else "", ", ".join(sensors), ", ".join(actuators)),
        f"--controllers {controller}",
        f"--environment {env}{walls}, steps={steps}",
        f"--evaluation {evaluation}",
        f"--random-seed {s['seed']}",
    ]
    if output:
        lines.insert(0, f"--output {output}")
    if evolving:
        kind = POPULATIONS[m["selection"]]
        lines.append(f"--behaviour classname=SwarmBehaviour, features={';'.join(x['feature'] for x in t['traits'])}")
        own = "" if m["selection"] == "cma" else f", mutationrate={m['mutation']}"
        if growing:
            own += f", addneuron={0.1 * m['growth']:g}, addconnection={0.2 * m['growth']:g}"
        lines += [f"--population classname={kind}, size={m['population']}, generations={m['generations']}, "
                  f"samples={m['samples']}{own}",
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
