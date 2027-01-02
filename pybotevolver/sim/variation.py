"""Differences between robots, and between simulation and reality (domain randomisation).

No two real robots are alike, and none is exactly like its model. With a ``--variation`` section
every robot of every trial gets its own small flaws: sensors that read high or low, a wheel that
is a little faster than the other, a slow reaction. A controller that scores well in all those
trials cannot rely on details that only exist in the simulator, so it copes better with a real
robot. See ``docs/real-robots.md``.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..config import Args
from .robots import DifferentialDriveRobot
from .sensors import DoubleParameterSensor
from .world import World

#: the values used at ``level=1``
DEFAULTS = dict(sensor_gain=0.2, sensor_offset=0.03, sensor_noise=0.03, sensor_failure=0.0,
                motor_gain=0.1, wheelbase=0.05, delay=1.0)


class Variation:
    """Draws the flaws of every robot once per trial and applies them at every step.

    The draws depend only on the world's seed, so all the genomes of a generation face the same
    robots, and adding a variation does not change where robots, lights or prey are placed.
    """

    def __init__(self, world: World, robot, args: Args):
        level = args.float("level", 1.0)
        unknown = [k for k in args.keys() if k.lower() not in DEFAULTS and k.lower() != "level"]
        if unknown:
            raise ValueError(f"Unknown --variation setting {unknown[0]!r}. Known: level, {', '.join(DEFAULTS)}")
        v = {k: args.float(k, d * level) for k, d in DEFAULTS.items()}
        if min(v.values()) < 0:
            raise ValueError("--variation settings cannot be negative")
        for k in ("sensor_gain", "motor_gain", "wheelbase"):
            if v[k] >= 1:
                raise ValueError(f"--variation {k} must be below 1")
        self.world, self.robot = world, robot
        self.gain, self.offset, self.noise = v["sensor_gain"], v["sensor_offset"], v["sensor_noise"]
        self.failure = v["sensor_failure"]
        self.max_delay = int(round(v["delay"]))
        self.wheeled = isinstance(robot, DifferentialDriveRobot)
        if not self.wheeled and ("motor_gain" in args or "wheelbase" in args):
            raise ValueError("--variation motor_gain and wheelbase need a robot with wheels")

        self._rngs: Dict[int, np.random.Generator] = {
            s: np.random.default_rng([s & 0xFFFFFFFFFFFFFFFF, 0x5EED]) for s in world.seeds.tolist()}
        n = world.num_robots
        self.motor = 1 + v["motor_gain"] * self._draw((n, 2))
        self.turn = 1 / (1 + v["wheelbase"] * self._draw((n,)))
        self.delay = np.floor((self._draw((n,)) + 1) / 2 * (self.max_delay + 1)).astype(int)
        self.sensors = [s for s in robot.sensors if not isinstance(s, DoubleParameterSensor)]
        self._flaws = [self._draw_flaws(s) for s in self.sensors]
        self._past: List[List[np.ndarray]] = [[] for _ in self.sensors]

    def _draw(self, shape) -> np.ndarray:
        """Uniform numbers in [-1, 1), (worlds, *shape), equal in worlds with equal seeds."""
        per_seed = {s: g.random(shape) * 2 - 1 for s, g in self._rngs.items()}
        return np.stack([per_seed[s] for s in self.world.seeds.tolist()])

    def _draw_flaws(self, sensor):
        shape = (self.world.num_robots, sensor.readings.shape[-1])
        gain, offset = 1 + self.gain * self._draw(shape), self.offset * self._draw(shape)
        works = (self._draw(shape) + 1) / 2 >= self.failure
        return gain, offset, works

    def after_sensing(self) -> None:
        """Replace the readings of every sensor by what the flawed robot reads."""
        w = self.world
        for sensor, (gain, offset, works), past in zip(self.sensors, self._flaws, self._past):
            r = sensor.readings
            if not sensor.on_off:
                r = r * gain + offset
                if self.noise > 0:
                    r = r + w.rng.standard_normal(r.shape) * self.noise
                if sensor.limits is not None:
                    r = np.clip(r, *sensor.limits)
            r = np.where(works, r, 0.0)
            if self.max_delay:
                past.insert(0, r)
                del past[self.max_delay + 1:]
                stack = np.stack(past)
                age = np.minimum(self.delay, len(past) - 1)
                r = np.take_along_axis(stack, age[None, :, :, None], 0)[0]
            sensor.readings = r

    def after_acting(self) -> None:
        """Bend the wheel speeds the actuators have just set."""
        if not self.wheeled:
            return
        wheel = self.world.wheel
        wheel *= self.motor
        mean, half = wheel.mean(-1), (wheel[..., 1] - wheel[..., 0]) / 2 * self.turn
        wheel[..., 0], wheel[..., 1] = mean - half, mean + half
