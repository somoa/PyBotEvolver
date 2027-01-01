"""Robots and sensors that stop working during a trial.

With a ``--failures`` section some robots of every trial break down on the way: they stop, and stay
where they are as obstacles. Others lose their sensors and carry on blind. It shows how well a swarm
copes with losing some of its members, or trains it to. See ``docs/failures.md``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from ..config import Args
from .sensors import DoubleParameterSensor
from .world import World

KEYS = ("robots", "sensors", "sensor_ids", "among", "start", "end")


def parse_amount(text, name: str = "robots"):
    """``"2"`` -> (2, False) and ``"40%"`` -> (0.4, True)."""
    text = str(text).strip()
    share = text.endswith("%")
    try:
        value = float(text[:-1]) / 100 if share else int(text)
    except ValueError:
        value = -1
    if value < 0 or (share and value > 1):
        raise ValueError(f"--failures {name} must be a number of robots, such as 2, or a share of them, such as 40%, "
                         f"not {text!r}")
    return value, share


class Failures:
    """Chooses which robots of every world fail, and when, and makes them fail.

    The choice depends only on the world's seed, so all the genomes of a generation face the same
    failures. With a higher number of failures the same robots fail, plus some more. ``broken`` and
    ``blind`` (worlds, robots) say who has stopped and who has lost sensors so far.
    """

    def __init__(self, world: World, robot, args: Args):
        unknown = [k for k in args.keys() if k.lower() not in KEYS]
        if unknown:
            raise ValueError(f"Unknown --failures setting {unknown[0]!r}. Known: {', '.join(KEYS)}")
        self.world, self.robot = world, robot
        start = args.float("start", 0.5)
        end = args.float("end", start)
        if not 0 <= start <= end <= 1:
            raise ValueError("--failures start and end are shares of the trial: 0 <= start <= end <= 1")
        ids = [int(x) for x in (args.str("sensor_ids") or "").replace(",", ";").split(";") if x.strip()]
        self.sensors = ([robot.sensor_with_id(i) for i in ids] if ids else
                        [s for s in robot.sensors if not isinstance(s, DoubleParameterSensor)])

        E, N = world.num_envs, world.num_robots
        may = world.robot_active.copy()
        if args.str("among"):
            from ..controllers.policies import parse_robot_selection
            may &= parse_robot_selection(args.str("among"), N, np.zeros(N, dtype=bool))
        draws: Dict[int, np.ndarray] = {
            s: np.random.default_rng([s & 0xFFFFFFFFFFFFFFFF, 0xFA11]).random((3, N)) for s in set(world.seeds.tolist())}
        u = np.stack([draws[s] for s in world.seeds.tolist()])                            # (E, 3, N)
        # place of every robot in the order of failing; those that cannot fail come last
        rank = np.argsort(np.argsort(np.where(may, u[:, 0], 2.0), axis=-1), axis=-1)
        n = may.sum(-1, keepdims=True)
        breaks = may & (rank < self._count(args, "robots", n))
        # sensors fail from the other end, so that both hit the same robot only when they have to
        blinds = may & (n - 1 - rank < self._count(args, "sensors", n))
        when = np.rint((start + (end - start) * u[:, 1:]) * world.steps).astype(np.int64)
        never = np.iinfo(np.int64).max
        self.break_time = np.where(breaks, when[:, 0], never)
        self.blind_time = np.where(blinds, when[:, 1], never)
        self.broken = np.zeros((E, N), dtype=bool)
        self.blind = np.zeros((E, N), dtype=bool)

    @staticmethod
    def _count(args: Args, key: str, n: np.ndarray) -> np.ndarray:
        value, share = parse_amount(args.str(key) or "0", key)
        return np.rint(value * n) if share else np.full_like(n, value)

    def after_sensing(self) -> None:
        """Start the failures that are due and blank the sensors that no longer work."""
        w = self.world
        self.blind = self.blind_time <= w.time
        now = self.break_time <= w.time
        if np.any(now & ~self.broken):
            self.broken = now
            w.robot_working = ~now
            self.robot.halt(now)
            self._drop_prey(now)
        for s in self.robot.sensors:
            off = self.broken | self.blind if s in self.sensors else self.broken
            if off.any():
                s.readings = np.where(off[..., None], 0.0, s.readings)

    def _drop_prey(self, robots: np.ndarray) -> None:
        w = self.world
        e, n = np.nonzero(robots & (w.carrying >= 0))
        w.prey_carrier[e, w.carrying[e, n]] = -1
        w.carrying[e, n] = -1

    def before_acting(self) -> None:
        """Whatever the controller wants, a broken robot does nothing."""
        if self.broken.any():
            for a in self.robot.actuators:
                a.switch_off(self.broken)

    def after_acting(self) -> None:
        if self.broken.any():
            self.robot.halt(self.broken)
