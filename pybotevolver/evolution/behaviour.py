"""Behaviour descriptions: a few numbers from 0 to 1 that say *how* a swarm acted in a trial,
as opposed to the fitness, which says how well it did. Novelty search and MAP-Elites use them
to tell solutions apart. Chosen with the ``--behaviour`` section of an experiment."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..config import Args, Config
from ..registry import lookup, no_old_methods, register
from ..sim.geometry import pairwise_distances, wrap_pi


class Behaviour:
    """Base class. ``update`` is called after every step, as for evaluation functions."""

    #: one name per value, used in tables and as axis labels
    names: List[str] = []

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        no_old_methods(cls, get_behaviour="behaviour")

    def __init__(self, simulator, args: Args):
        self.simulator = simulator
        self.args = args

    def update(self, simulator) -> None:
        pass

    def reset(self, simulator) -> None:
        """Start again, for a simulator that has been reset."""
        self.__init__(simulator, self.args)

    def behaviour(self) -> np.ndarray:
        """Description of every world, shape (num_envs, len(names)), with values from 0 to 1."""
        raise NotImplementedError


def _top_speeds(robot) -> Tuple[float, float]:
    """Fastest speed (m/s) and turn (rad/s) that the robot's motors allow."""
    for a in robot.actuators:
        if hasattr(a, "max_turn"):
            return float(a.max_speed), float(a.max_turn)
        if hasattr(a, "max_speed"):
            v = float(a.max_speed)
            return v, 2 * v / float(getattr(robot, "distance_wheels", robot.diameter))
    return 1.0, np.pi


def split_list(text: Optional[str]) -> List[str]:
    return [x.strip() for x in (text or "").replace(";", ",").split(",") if x.strip()]


@register("behaviour")
class SwarmBehaviour(Behaviour):
    """Describes a trial with the traits listed in ``features`` (see :data:`FEATURES`), averaged
    over the robots and the steps. ``low`` and ``high`` give the values that count as 0 and 1, for
    traits of which a task only uses a small part of the range."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.names = split_list(args.str("features")) or ["speed", "spread"]
        unknown = [n for n in self.names if n not in FEATURES]
        if unknown:
            raise ValueError(f"Unknown behaviour feature {', '.join(unknown)}. Known: {', '.join(FEATURES)}")
        n = len(self.names)
        self.low = self._limits("low", 0.0, n)
        self.high = self._limits("high", 1.0, n)
        if np.any(self.high <= self.low):
            raise ValueError("--behaviour: every value of high must be above the one of low")
        w, env = simulator.world, simulator.environment
        self.max_speed, self.max_turn = _top_speeds(simulator.robot)
        # half the width and height of the space the robots are meant to use
        limit = w.boundary or (0.0 if env.args.bool("arena") else env.forage_limit)
        self.half = np.array([limit, limit] if limit else [w.width / 2, w.height / 2], dtype=float)
        self.reach = float(self.half.min())
        self.robots = np.maximum(w.robot_active.sum(-1), 1)
        self.total = np.zeros((w.num_envs, n))
        self.steps = 0
        self.visited = np.zeros((w.num_envs, 10, 10), dtype=bool)
        self._remember(w)

    def _limits(self, key: str, default: float, n: int) -> np.ndarray:
        v = [float(x) for x in split_list(self.args.str(key))] or [default]
        if len(v) not in (1, n):
            raise ValueError(f"--behaviour: {key} needs one value, or one for each of the {n} features")
        return np.broadcast_to(np.asarray(v), n).astype(float)

    def _remember(self, w) -> None:
        self.last_pos, self.last_ori, self.last_z = w.robot_pos.copy(), w.robot_ori.copy(), w.robot_z.copy()

    def robot_mean(self, values: np.ndarray) -> np.ndarray:
        """Average over the robots that exist: (worlds, robots) -> (worlds,)."""
        return np.where(self.simulator.world.robot_active, values, 0.0).sum(-1) / self.robots

    def update(self, simulator):
        w = simulator.world
        for k, name in enumerate(self.names):
            f = FEATURES[name]
            if f.each_step:
                self.total[:, k] += np.clip(f(self, w), 0, 1)
            elif name == "explored":
                self._visit(w)
        self.steps += 1
        self._remember(w)

    def _visit(self, w) -> None:
        cell = np.clip(((w.robot_pos / self.half + 1) * 5).astype(int), 0, 9)
        e, n = np.nonzero(w.robot_active)
        self.visited[e, cell[e, n, 0], cell[e, n, 1]] = True

    def behaviour(self):
        w = self.simulator.world
        out = self.total / max(self.steps, 1)
        for k, name in enumerate(self.names):
            if not FEATURES[name].each_step:
                out[:, k] = FEATURES[name](self, w)
        return np.clip((out - self.low) / (self.high - self.low), 0, 1)


#: name -> function of (behaviour, world) that gives one value from 0 to 1 per world
FEATURES: Dict[str, Callable] = {}


def feature(name: str, each_step: bool = True):
    """Register a trait for :class:`SwarmBehaviour`. With ``each_step`` it is computed after every
    step and averaged; otherwise once, at the end of the trial."""
    def deco(f):
        f.each_step = each_step
        FEATURES[name] = f
        return f
    return deco


@feature("speed")
def _speed(b, w):
    d2 = ((w.robot_pos - b.last_pos) ** 2).sum(-1)
    if w.dims == 3:
        d2 = d2 + (w.robot_z - b.last_z) ** 2
    return b.robot_mean(np.minimum(np.sqrt(d2) / (b.max_speed * w.dt), 1))


@feature("turning")
def _turning(b, w):
    return b.robot_mean(np.minimum(np.abs(wrap_pi(w.robot_ori - b.last_ori)) / (b.max_turn * w.dt), 1))


@feature("spread")
def _spread(b, w):
    pos = np.where(w.robot_active[..., None], w.robot_pos, 0.0)
    middle = pos.sum(1) / b.robots[:, None]
    return b.robot_mean(np.linalg.norm(w.robot_pos - middle[:, None], axis=-1)) / b.reach


@feature("neighbour")
def _neighbour(b, w):
    d = pairwise_distances(w.robot_pos, w.robot_pos)
    other = w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
    near = np.where(other, d, np.inf).min(-1)
    return b.robot_mean(np.minimum(near / b.reach, 1))


@feature("centre")
def _centre(b, w):
    return b.robot_mean(np.linalg.norm(w.robot_pos, axis=-1)) / b.reach


@feature("alignment")
def _alignment(b, w):
    return np.hypot(b.robot_mean(np.cos(w.robot_ori)), b.robot_mean(np.sin(w.robot_ori)))


@feature("touching")
def _touching(b, w):
    return b.robot_mean(w.collided)


@feature("carrying")
def _carrying(b, w):
    return b.robot_mean(w.carrying >= 0)


@feature("height")
def _height(b, w):
    return b.robot_mean(w.robot_z) / (w.ceiling or 2 * b.reach)


@feature("explored", each_step=False)
def _explored(b, w):
    return b.visited.mean((1, 2))


@feature("finalx", each_step=False)
def _final_x(b, w):
    return b.robot_mean(w.robot_pos[..., 0]) / (2 * b.half[0]) + 0.5


@feature("finaly", each_step=False)
def _final_y(b, w):
    return b.robot_mean(w.robot_pos[..., 1]) / (2 * b.half[1]) + 0.5


def behaviour_args(config: Config) -> Optional[Args]:
    """The ``--behaviour`` section (``--behavior`` works too), or None."""
    return config.get("--behaviour") or config.get("--behavior")


def create_behaviour(simulator, args: Args) -> Behaviour:
    return lookup("behaviour", args.classname() or "SwarmBehaviour")(simulator, args)


def behaviour_names(config: Config) -> List[str]:
    from ..sim.simulator import Simulator
    return list(create_behaviour(Simulator(config, [config.random_seed], steps=1), behaviour_args(config)).names)
