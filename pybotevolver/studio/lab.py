"""Short functions for programming and training swarms, made for notebooks.

They work on ordinary PyBotEvolver experiments (:class:`~pybotevolver.config.Config`), so they mix freely with the
rest of the Python API. In the Swarm Studio their results are drawn on the page. In Jupyter they become a picture,
and in a plain script a line of text.
"""
from __future__ import annotations

import io
import math
import os
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..config import Args, Config, load_config
from ..controllers.controllers import Controller
from ..controllers.nn_io import build_inputs, build_outputs
from ..evolution.evaluation import _PerRobotEvaluationFunction
from ..registry import _REGISTRIES, _ensure_loaded, register
from ..sim.sensors import Sensor
from . import record as _record
from .display import publish, shown

TEST_SEED = 987654321          # the layouts that the Swarm Lab tests on too
COLOURS = ("#257de0", "#f47230", "#00b894")


# ------------------------------------------------------------------------------- results
class Result:
    """Something the page can draw. ``kind`` and ``data()`` are what it gets."""

    kind = ""

    def data(self) -> Dict[str, Any]:
        raise NotImplementedError

    def plot(self, ax=None):
        raise NotImplementedError

    def _studio_(self):
        return self.kind, self.data()

    def _repr_png_(self):              # Jupyter
        import matplotlib.pyplot as plt
        out, ax = io.BytesIO(), self.plot()
        ax.figure.savefig(out, format="png", dpi=110, bbox_inches="tight")
        plt.close(ax.figure)
        return out.getvalue()


def _axes(ax, size=(6.5, 4)):
    if ax is None:
        import matplotlib.pyplot as plt
        ax = plt.subplots(figsize=size)[1]
        ax.spines[["top", "right"]].set_visible(False)
    return ax


class Replay(Result):
    """One recorded trial. ``score`` is what the swarm got, ``paths`` where the robots went, in metres:
    an array (moments, robots, 2)."""

    kind = "replay"

    def __init__(self, recording: Dict[str, Any], title: str):
        self.recording, self.title = recording, title

    @property
    def score(self) -> float:
        return self.recording["score"][-1]

    @property
    def paths(self) -> np.ndarray:
        d = self.recording
        return np.array(d["pose"], dtype=float).reshape(d["frames"], d["robots"], 3)[..., :2] / 1000

    def data(self):
        return dict(self.recording, title=self.title)

    def plot(self, ax=None):
        """The paths of the robots, seen from above. Each ends in a dot."""
        import matplotlib.patches as shapes
        d, ax = self.recording, _axes(ax, (5, 5))
        for x, y, w, h in d["walls"]:
            ax.add_patch(shapes.Rectangle((x - w / 2, y - h / 2), w, h, color="#59636f"))
        for x, y, _, r in d["nests"]:
            ax.add_patch(shapes.Circle((x, y), r, color="#dfe6df"))
        for x, y, r in d["lights"]:
            ax.add_patch(shapes.Circle((x, y), r, color="#f2a600"))
        for n in range(d["robots"]):
            p, c = self.paths[:, n], COLOURS[d["groups"][n] % len(COLOURS)]
            ax.plot(*p.T, color=c, lw=1.2, alpha=0.7)
            ax.plot(*p[-1], "o", color=c, ms=7)
        half = d["size"] / 2 * 1.03
        ax.set(xlim=(-half, half), ylim=(-half, half), aspect="equal", title=self.title)
        return ax

    def __repr__(self):
        return f"{self.title}: {self.recording['robots']} robots, {self.recording['seconds']:g} s, score {self.score:.3f}"


class Training(Result):
    """What :func:`train` returns.

    ``experiment`` and ``genome`` are the trained controller (``genome`` is None after deep reinforcement learning,
    whose policies are files named in the experiment), ``history`` has one dict for each generation or training round
    with ``k``, ``x`` (steps taken by all robots), ``t`` (seconds), ``score``, ``low`` and ``high``, and ``folder``
    is where the files are, if there are any."""

    kind = "training"

    def __init__(self, experiment: Config, name: str, method: str):
        self.experiment, self.name, self.method = experiment, name, method
        self.genome: Optional[np.ndarray] = None
        self.history: List[Dict[str, float]] = []
        self.folder: Optional[str] = None
        self.state, self.seconds = "training", 0.0
        self.total: Optional[int] = None           # generations asked for
        self._replay: Optional[Dict[str, Any]] = None

    @property
    def score(self) -> float:
        """The last score of the learning curve. :func:`evaluate` gives a fairer one."""
        return self.history[-1]["score"] if self.history else float("nan")

    def data(self):
        return dict(name=self.name, method=self.method, state=self.state, seconds=round(self.seconds, 1), total=self.total,
                    rows=self.history, replay=self._replay)

    def plot(self, ax=None):
        return curves(self).plot(ax)

    def __repr__(self):
        what = "generations" if self.method == "evolution" else "rounds"
        return f"{self.name}: {len(self.history)} {what} in {self.seconds:.0f} s, score {self.score:.3f}"


class Curves(Result):
    kind = "curves"

    def __init__(self, trainings: Mapping[str, Training]):
        self.trainings = dict(trainings)

    def data(self):
        return dict(series=[dict(name=k, method=t.method, rows=t.history) for k, t in self.trainings.items()])

    def plot(self, ax=None):
        ax = _axes(ax)
        for (name, t), c in zip(self.trainings.items(), COLOURS):
            ax.plot([r["x"] for r in t.history], [r["score"] for r in t.history], color=c, lw=2, label=name)
        ax.set(xlabel="steps taken by all robots in training", ylabel="score")
        ax.legend(frameon=False)
        return ax

    def __repr__(self):
        return "\n".join(f"{k}: score {t.score:.3f}" for k, t in self.trainings.items())


class Scores(Result):
    """The scores of one controller on many layouts: ``scores`` is the array, ``mean`` and ``sd`` sum it up."""

    kind = "scores"

    def __init__(self, scores: np.ndarray, title: str):
        self.scores, self.title = np.asarray(scores, dtype=float), title

    @property
    def mean(self) -> float:
        return float(self.scores.mean())

    @property
    def sd(self) -> float:
        return float(self.scores.std())

    def data(self):
        return dict(title=self.title, mean=self.mean, sd=self.sd, scores=np.sort(self.scores).round(5).tolist())

    def plot(self, ax=None):
        ax = _axes(ax)
        ax.hist(self.scores, bins=15, color=COLOURS[0])
        ax.set(xlabel="score", ylabel="layouts", title=self.title)
        return ax

    def __repr__(self):
        return (f"{self.title}: {self.mean:.3f} on average over {len(self.scores)} layouts "
                f"(standard deviation {self.sd:.3f}, from {self.scores.min():.3f} to {self.scores.max():.3f})")


# ------------------------------------------------------------------------------- pieces made of functions
def _register(kind: str, function: Callable, base: type, **members) -> str:
    """Register ``base`` driven by ``function`` under a new name made from the function's own."""
    _ensure_loaded()
    stem = "".join(c for c in getattr(function, "__name__", "").replace("<lambda>", "") if c.isalnum() or c == "_") or "made"
    name, k = stem, 1
    while name.lower() in _REGISTRIES.get(kind, {}):      # older experiments keep the function they were made with
        k += 1
        name = f"{stem}_{k}"
    register(kind)(type(name, (base,), dict(members, function=staticmethod(function), __doc__=function.__doc__)))
    return name


class _FunctionFitness(_PerRobotEvaluationFunction):
    function: Callable

    def update(self, simulator):
        w = simulator.world
        points = np.asarray(self.function(w), dtype=float)
        if points.shape == (w.E,):
            points = np.repeat(points[:, None], w.N, axis=1)
        if points.shape != (w.E, w.N):
            raise ValueError(f"{type(self).__name__} must return one number per robot, an array of shape (world.E, world.N) = "
                             f"({w.E}, {w.N}), or one per world, ({w.E},). It returned {points.shape}")
        self.robot_fitness += np.where(w.robot_active, points, 0) / w.steps


class _FunctionSensor(Sensor):
    function: Callable
    values = 1

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.n_values = self.nn_values = self.values
        self.readings = np.zeros((world.E, world.N, self.values))

    def update(self):
        w = self.world
        r = np.asarray(self.function(w), dtype=float)
        if r.shape == (w.E, w.N):
            r = r[..., None]
        if r.shape != self.readings.shape:
            raise ValueError(f"{type(self).__name__} must return an array of shape (world.E, world.N) = ({w.E}, {w.N})"
                             + (f" with {self.values} values per robot" if self.values > 1 else "") + f". It returned {r.shape}")
        self.readings = r


def with_fitness(experiment: Config, fitness: Union[str, Callable], **settings) -> Config:
    """A copy of ``experiment`` that scores the robots with ``fitness``, for evolution and as the reward of deep RL.

    ``fitness`` is the name of an evaluation function, with its ``settings``, or a function of your own. Yours is
    called after every step with the world and returns the points of every robot, an array (world.E, world.N):
    ``E`` worlds are simulated side by side, with ``N`` robots each. The score of a trial is the average point."""
    name = fitness if isinstance(fitness, str) else _register("evaluation", fitness, _FunctionFitness)
    cfg = experiment.copy()
    cfg["--evaluation"] = Args(dict(classname=name, **settings))
    ctrl = cfg.get("--controllers")
    groups = ctrl.sub("groups") if ctrl is not None else None
    for owner in [groups.sub(g) for g in groups] if groups else [ctrl] if ctrl is not None else []:
        reward = owner.sub("reward")
        if reward is not None:
            owner.set("reward", dict(classname=name, scale=reward.str("scale", "1"), **settings))
    if groups:
        ctrl.set("groups", groups)
    return cfg


def with_sensor(experiment: Config, sensor: Union[str, Callable], values: int = 1, **settings) -> Config:
    """A copy of ``experiment`` whose robots have one more sensor.

    ``sensor`` is the name of a sensor, with its ``settings``, or a function of your own. Yours is called before every
    step with the world and returns what every robot reads, from 0 to 1: an array (world.E, world.N), or
    (world.E, world.N, values) for a sensor with several ``values``."""
    if isinstance(sensor, str):
        name = sensor
    else:
        name = _register("sensor", sensor, _FunctionSensor, values=int(values))
    cfg = experiment.copy()
    robots = cfg["--robots"]
    sensors = robots.sub("sensors") or Args()
    sid = 1 + max([sensors.sub(s).int("id", 0) for s in sensors], default=0)
    sensors.set(f"{name}_{sid}", dict(classname=name, id=sid, **settings))
    robots.set("sensors", sensors)
    return cfg


# ------------------------------------------------------------------------------- robots programmed by hand
WORDS = {"light": "LightTypeSensor", "robots": "RobotSensor", "food": "PreySensor", "nest": "NestSensor", "walls": "WallRaySensor",
         "carrying": "PreyCarriedSensor", "speed": "CrazyflieVelocitySensor"}
INFRARED = ("ThymioProximitySensor", "EPuckProximitySensor", "CrazyflieRangerSensor")
FRIENDLY = {**{v: k for k, v in WORDS.items()}, **{x: "infrared" for x in INFRARED}}


class Reading(list):
    """What a sensor reads: a list with a number for each direction or value, from 0 (nothing) to 1 (very close).
    ``front``, ``left``, ``back`` and ``right`` are the strongest value on that side."""

    def __init__(self, values, angles):
        super().__init__(values)
        self._angles = angles

    def _side(self, test) -> float:
        return max((v for v, a in zip(self, self._angles) if test(a)), default=0.0)

    front = property(lambda self: self._side(lambda a: abs(a) <= 46))
    back = property(lambda self: self._side(lambda a: abs(a) >= 134))
    left = property(lambda self: self._side(lambda a: 10 < a < 170))
    right = property(lambda self: self._side(lambda a: -170 < a < -10))
    strongest = property(lambda self: max(self, default=0.0))


class Me:
    """The robot that a program is driving, for one step.

    * ``me.sense("light")``: a :class:`Reading`. The names are light, robots, food, nest, walls, infrared, carrying
      and speed, if the robot has that sensor, or the class name of any sensor it has.
    * ``me.wheels(left, right)``: wheel speeds from -1 (full speed backwards) to 1. A robot that says nothing stands still.
    * ``me.motors(left, right)``: the vibration motors of a Kilobot, from 0 to 1. ``me.say(number)`` broadcasts, 0 to 1.
    * ``me.fly(forward, turn_left, climb)``: for flying robots, each from -1 to 1.
    * ``me.pick(True)``: pick up food in reach and hold on to it. ``me.pick(False)``: let go.
    * ``me.memory``: a dict that lasts for the whole trial. ``me.number``: which robot this is, from 0.
      ``me.time``: seconds since the start. ``me.random()``: a random number from 0 to 1.
    """

    __slots__ = ("_c", "_e", "number", "_out", "memory")

    def __init__(self, controller, e, n, out, memory):
        self._c, self._e, self.number, self._out, self.memory = controller, e, n, out, memory

    @property
    def time(self) -> float:
        return self._c.world.time * self._c.world.dt

    def random(self) -> float:
        return float(self._c.random.random())

    def sense(self, name: str) -> Reading:
        k = self._c.find(name)
        return Reading(self._c.values[k][self._e, self.number].tolist(), self._c.angles[k])

    def _set(self, actuator: str, numbers, signed=True):
        at = self._c.slots.get(actuator)
        if at is None:
            raise ValueError(f"This robot has no {actuator}. It has: {', '.join(self._c.slots) or 'no actuators'}")
        for k, v in zip(range(at[0], at[1]), numbers):
            v = float(v)
            if math.isnan(v):
                raise ValueError("A robot was told to move at a speed that is not a number")
            self._out[k] = min(1.0, max(0.0, (v + 1) / 2 if signed else v))

    def wheels(self, left: float, right: float) -> None:
        self._set("TwoWheelActuator", (left, right))

    def fly(self, forward: float = 0, turn_left: float = 0, climb: float = 0) -> None:
        self._set("MultirotorActuator", (forward, turn_left, climb))

    def motors(self, left: float, right: float) -> None:
        self._set("KilobotMotorActuator", (left, right), signed=False)

    def say(self, *numbers: float) -> None:
        self._set("KilobotMessageActuator", numbers, signed=False)

    def pick(self, on: bool = True) -> None:
        self._set("PreyPickerActuator", (1 if on else 0,), signed=False)


SENSES = [*WORDS, "infrared"]
PROGRAMS: List[Callable] = []

ACTUATORS = {"TwoWheelActuator": "wheels", "KilobotMotorActuator": "motors", "MultirotorActuator": "fly", "PreyPickerActuator": "pick"}


def abilities(experiment: Config) -> List[str]:
    """What there is in an experiment, so that the tools only offer code that works with it: the names of the sensors
    (for ``me.sense``) and of the actuators (``wheels``, ``motors``, ``fly``, ``pick``), ``a light``, ``a nest`` and
    ``some food`` in the world, ``deliveries`` if delivered food is counted, and ``evolution``."""
    from ..experiment import make_simulator
    sim = make_simulator(experiment, seeds=[1])
    world, robot = sim.world, sim.robot
    out = {FRIENDLY.get(type(s).__name__, type(s).__name__) for s in robot.sensors}
    out |= {ACTUATORS.get(type(a).__name__, type(a).__name__) for a in robot.actuators}
    out |= {what for what, there in (("a light", world.light_pos.shape[1]), ("a nest", world.nest_pos.shape[1]),
                                     ("some food", world.carrying.size and world.prey_pos.shape[1]),
                                     ("deliveries", "foraged" in world.stats)) if there}
    if experiment.get("--rl") is None and experiment.get("--population") is not None:
        out.add("evolution")
    return sorted(out)


@register("controller")
class ProgramController(Controller):
    """Runs a Python function for every robot in every step (see :func:`by_hand`)."""

    def __init__(self, world, robot, args):
        super().__init__(world, robot, args)
        self.inputs, self.outputs = build_inputs(robot, Args()), build_outputs(robot, Args())
        self.program = PROGRAMS[args.int("program")]
        self.random = np.random.default_rng(world.rng.integers(2 ** 62))
        described = [_record.describe(i.sensor) for i in self.inputs]
        self.angles = [[(math.degrees(a) + 180) % 360 - 180 for a in d.get("angles") or d["facing"]] if "angles" in d or "facing" in d
                       else [math.degrees(math.atan2(y, x)) if x or y else 90.5 for x, y, _ in d["beams"]] if "beams" in d
                       else [] for d in described]
        self.slots, k = {}, 0
        for o in self.outputs:
            self.slots[type(o.actuator).__name__] = (k, k + o.n)
            k += o.n
        still = np.full(k, 0.5)
        for name, (a, b) in self.slots.items():
            if name not in ("TwoWheelActuator", "MultirotorActuator"):
                still[a:b] = 0
        self.still, self._found, self.values = still, {}, []
        self.reset()

    def reset(self):
        self.memory = [[{} for _ in range(self.world.N)] for _ in range(self.world.E)]

    def find(self, name: str) -> int:
        k = self._found.get(name)
        if k is None:
            kinds = [type(i.sensor).__name__ for i in self.inputs]
            word = str(name).strip().lower()
            wanted = {WORDS.get(word, word).lower()} | ({x.lower() for x in INFRARED} if word == "infrared" else set())
            k = next((i for i, kind in enumerate(kinds) if kind.lower() in wanted), None)
            if k is None:
                has = [FRIENDLY.get(x, x) for x in kinds]
                e = ValueError(f"This robot has no sensor called {name!r}. It has: {', '.join(has) or 'no sensors'}")
                e.sensor = (str(name), has)         # for hints.py
                raise e
            self._found[name] = k
        return k

    def control_step(self):
        w = self.world
        self.values = [i.values() for i in self.inputs]
        out = np.tile(self.still, (w.E, w.N, 1))
        for e, n in np.argwhere(w.robot_active & w.robot_working).tolist():
            self.program(Me(self, e, n, out[e, n], self.memory[e][n]))
        for o, (a, b) in zip(self.outputs, self.slots.values()):
            o.apply(out[..., a:b])


def by_hand(experiment: Config, program: Callable[[Me], None]) -> Config:
    """A copy of ``experiment`` whose robots follow ``program`` instead of a neural network. It is called for
    every robot in every step with a :class:`Me`::

        def follow_light(me):
            light = me.sense("light")
            if light.left > light.right:
                me.wheels(0.2, 1)
            else:
                me.wheels(1, 0.2)

        watch(by_hand(experiment, follow_light))
    """
    if not callable(program):
        raise TypeError("by_hand needs a function, such as by_hand(experiment, my_robot), without brackets after its name")
    cfg = experiment.copy()
    PROGRAMS.append(program)
    cfg["--controllers"] = f"classname=ProgramController,program={len(PROGRAMS) - 1}"
    return cfg


# ------------------------------------------------------------------------------- watch and evaluate
def _title(cfg: Config) -> str:
    ctrl = cfg.get("--controllers")
    if ctrl is not None and ctrl.classname() == "ProgramController":
        return getattr(PROGRAMS[ctrl.int("program")], "__name__", "program")
    return "Untrained robots"


def _controller(what, genome):
    """(experiment, genome, title) of something to run. Networks that nobody has trained get random weights."""
    from ..experiment import make_simulator
    if isinstance(what, Training):
        if what.genome is None and what.method == "evolution":
            raise ValueError("This training was stopped before its first generation ended")
        return what.experiment, what.genome if genome is None else genome, what.name
    if not isinstance(what, Config):
        raise TypeError(f"Expected an experiment or the result of train(), not {type(what).__name__}")
    cfg = what.copy()
    if cfg.get("--evaluation") is None:
        cfg["--evaluation"] = "classname=EmptyEvaluationFunction"
    ctrl = make_simulator(cfg, steps=1).controller
    waiting = [g.name for g in getattr(ctrl, "groups", []) if g.policy.trainable and not g.policy.ready]
    if waiting:                                # waiting to be trained with deep RL
        from ..rl.train import set_group_policy
        for g in waiting:
            set_group_policy(cfg, g, Args("classname=NetworkPolicy"))
        ctrl = make_simulator(cfg, steps=1).controller
    title = "Trained robots" if genome is not None else _title(cfg)
    if genome is None and ctrl.evolvable:
        genome = np.random.default_rng(cfg.random_seed).standard_normal(ctrl.genome_length) * 2
    return cfg, genome, title


def _notes(d: Dict[str, Any]) -> List[str]:
    """What stands out in a trial of someone's own program, as something to think about."""
    pose = np.array(d["pose"], dtype=float).reshape(d["frames"], d["robots"], 3)
    way = np.linalg.norm(np.diff(pose[..., :2], axis=0), axis=-1).sum(0) / 1000
    touching = np.array(d["hits"], dtype=bool).reshape(d["frames"], d["robots"]).mean()
    out, still = [], int((way < 2 * d["radius"]).sum())
    if still:
        out.append(f"{still} of {d['robots']} robots hardly moved. What were they waiting for?" if still < d["robots"]
                   else "The robots hardly moved. What does your program tell them when nothing is in sight?")
    if touching > 0.15:
        out.append(f"The robots were touching something {100 * touching:.0f}% of the time. Could they notice it earlier?")
    return out


def watch(what: Union[Config, Training], genome: Optional[np.ndarray] = None, seed: int = 1, robots: Optional[int] = None,
          stopped: int = 0, blind: int = 0) -> Replay:
    """Simulate one trial and show it.

    ``what`` is an experiment, or the result of :func:`train`. An experiment nobody has trained runs with a random
    network. ``seed`` picks the layout, ``robots`` changes how many there are, and ``stopped`` robots break down and
    ``blind`` ones lose their sensors halfway."""
    cfg, g, title = _controller(what, genome)
    recording = _record.record(cfg, g, int(seed), robots, int(stopped), int(blind))
    ctrl = cfg.get("--controllers")
    if ctrl is not None and ctrl.classname() == "ProgramController" and not stopped and not blind:
        recording["notes"] = _notes(recording)
    return Replay(recording, title)


def evaluate(what: Union[Config, Training], genome: Optional[np.ndarray] = None, layouts: int = 50,
             robots: Optional[int] = None, stopped: int = 0, blind: int = 0) -> Scores:
    """Score a controller on ``layouts`` it has never seen. They are the same ones every time, and the first 50 are
    those of the Swarm Lab, so results can be compared. The other arguments are those of :func:`watch`."""
    from ..web.replay import LOCK, _simulator
    cfg, g, title = _controller(what, genome)
    seeds = np.random.default_rng(TEST_SEED).integers(0, 2 ** 62, size=int(layouts))
    with LOCK:
        sim, ev = _simulator(cfg, g, seeds, robots, int(stopped), int(blind))
        sim.run()
        return Scores(np.asarray(ev.get_fitness(), dtype=float), title)


def curves(*trainings: Union[Training, Mapping[str, Training], Sequence[Training]]) -> Curves:
    """The learning curves of up to three trainings in one chart: ``curves(a, b)`` or ``curves({"small": a, "big": b})``."""
    named: Dict[str, Training] = {}
    for t in trainings:
        for name, x in t.items() if isinstance(t, Mapping) else [(None, y) for y in ([t] if isinstance(t, Training) else t)]:
            if not isinstance(x, Training):
                raise TypeError(f"curves draws results of train(), not {type(x).__name__}")
            label, k = name or x.name, 1
            while label in named:
                k += 1
                label = f"{name or x.name} ({k})"
            named[label] = x
    if not 1 <= len(named) <= len(COLOURS):
        raise ValueError(f"curves draws one to {len(COLOURS)} trainings in a chart, not {len(named)}")
    return Curves(named)


# ------------------------------------------------------------------------------- training
class _Live:
    """Keeps the page up to date while something trains. It is the ``progress`` of the web worker too."""

    def __init__(self, result: Training, live: bool, picture: Optional[Callable[[], Dict]] = None):
        self.result, self.live, self.picture = result, live, picture
        self.start, self.reason = time.time(), None
        self.id = shown(result)
        self.sent = self.drawn = self.cost = 0.0

    def row(self, k, experience, score, low, high):
        r, now = self.result, time.time()
        r.seconds = now - self.start
        r.history.append(dict(k=int(k), x=int(experience), t=round(r.seconds, 2),
                              score=round(float(score), 5), low=round(float(low), 5), high=round(float(high), 5)))
        if self.live and self.picture and now - self.drawn > max(3, 20 * self.cost):     # at most 5% of the time
            self._draw()
        if self.live and time.time() - self.sent > 0.25:
            self.show()

    def _draw(self):
        t = time.time()
        self.result._replay = self.picture()
        self.drawn = time.time()
        self.cost = self.drawn - t

    def show(self):
        self.sent = time.time()
        publish(self.result, self.id)

    def should_stop(self) -> bool:
        return False

    def finish(self, state: str):
        r = self.result
        r.state, r.seconds = state, time.time() - self.start
        if self.picture and self.live:
            self._draw()
        else:
            r._replay = None
        self.show()


def _evolve(cfg: Config, result: Training, live: bool) -> None:
    from ..evolution.evolution import create_evolution
    if not hasattr(os, "fork") and any(issubclass(c, (_FunctionFitness, _FunctionSensor)) or c.__module__ == "__main__"
                                       for reg in list(_REGISTRIES.values()) for c in reg.values()):
        cfg["--executor"] = "classname=SequentialTaskExecutor"     # other processes would not know the notebook's functions
    evo = create_evolution(cfg, quiet=True)
    pop = evo.population
    result.total, result.folder = pop.generations, cfg.value("--output")
    per_network = pop.samples * evo.env_steps * cfg["--robots"].int("numberofrobots", 1)
    tested = [0]
    progress = _Live(result, live, lambda: _record.record(cfg, result.genome, 1))
    progress.show()

    def on_generation(p):
        tested[0] += len(p.genomes)
        result.genome = np.array(p.best_genome)
        progress.row(p.generation, tested[0] * per_network, p.highest, p.average, p.highest)

    try:
        evo.run(on_generation)
    except KeyboardInterrupt:
        if result.genome is None:
            result.state = "stopped"
            publish(result, progress.id)
            raise
        return progress.finish("stopped")
    progress.finish("done")


RL_DEFAULTS = dict(timesteps=300000, worlds=16, hidden="64;64", learningrate=0.003, gamma=0.99)


def _learn(cfg: Config, result: Training, live: bool) -> None:
    from ..rl.train import train_rl as train_any
    folder = cfg.value("--output")
    if not folder:
        k = 1
        while os.path.exists(os.path.join("runs", f"studio-{k}")):
            k += 1
        folder = os.path.join("runs", f"studio-{k}")
    result.folder = folder
    os.makedirs(folder, exist_ok=True)
    rl = cfg["--rl"]
    own = (rl.str("trainer", "") or "").lower() == "multigroup"

    def trained():
        result.experiment = load_config(os.path.join(folder, "_policy.conf"))
        return _record.record(result.experiment, None, 1)

    progress = _Live(result, live)          # no pictures on the way: they would change the random numbers of the training
    progress.show()
    if own:
        from ..web.worker import train_rl
        for k, v in RL_DEFAULTS.items():
            if k not in rl:
                rl.set(k, v)
        stopped = []

        class Progress:                     # a stop between two rounds saves what was learned
            row = staticmethod(progress.row)
            should_stop = staticmethod(lambda: bool(stopped))

        import signal
        import threading
        main = threading.current_thread() is threading.main_thread()
        if main:
            before = signal.signal(signal.SIGINT, lambda *_: stopped.append(1))
        try:
            train_rl(cfg, folder, Progress)
        finally:
            if main:
                signal.signal(signal.SIGINT, before)
        state = "stopped" if stopped else "done"
    else:
        train_any(cfg, output=folder)       # Stable-Baselines3; prints its progress
        state = "done"
    if live:
        progress.picture = trained
    else:
        trained()
    progress.finish(state)


def train(experiment: Config, name: str = "", live: bool = True) -> Training:
    """Train the controller of ``experiment``: with deep reinforcement learning if it has an ``--rl`` section,
    otherwise with evolution.

    The page shows the learning curve and the best robots so far while it works. ``live=False`` leaves the robots
    out. Stop it at any time: it keeps what it has learned. ``name`` is used in charts."""
    if not isinstance(experiment, Config):
        raise TypeError(f"train needs an experiment, not {type(experiment).__name__}")
    ctrl = experiment.get("--controllers")
    if ctrl is not None and ctrl.classname() == "ProgramController":
        raise ValueError("These robots follow a program written by hand, so there is nothing to train. Use watch or evaluate")
    if experiment.get("--evaluation") is None:
        raise ValueError("This experiment has no --evaluation section, so nothing says which robots are better")
    cfg = experiment.copy()
    learning = cfg.get("--rl") is not None
    result = Training(cfg, name or ("Deep RL" if learning else "Evolution"), "rl" if learning else "evolution")
    (_learn if learning else _evolve)(cfg, result, live)
    return result
