"""Kilobot, the tiny robot made for swarms of hundreds, for planar worlds.

* ``KilobotRobot``: a 3.3 cm disc on three stiff legs, pushed along by two vibration motors.
* ``KilobotMotorActuator`` / ``KilobotMotorNNOutput``: the power of the two motors.
* ``KilobotLightSensor``: one ambient light sensor, which cannot tell where the light comes from.
* ``KilobotMessageActuator`` / ``KilobotMessageNNOutput``: broadcasts a few numbers to nearby robots.
* ``KilobotNeighborSensor``: distance to the closest robot heard, how many were heard, and the
  closest one's message.

Speeds, communication range and the 2 mm distance error are from Rubenstein et al., "Kilobot: A low
cost scalable robot system for collective behaviors" (ICRA 2012). The body, legs and light sensor
places follow the Kilobot plugin of the ARGoS simulator (https://github.com/ilpincy/argos3-kilobot).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ..config import Args
from ..registry import register
from .actuators import Actuator
from .kernels import _maybe_jit, normal_pair, random
from .robots import DifferentialDriveRobot
from .sensors import Sensor
from .world import World

RADIUS = 0.0165
DISTANCE_LEGS = 0.025        # between the two rear legs
LEG_OFFSET = 0.0092          # the rear legs sit this far behind the centre of the body
MAX_SPEED = 0.01             # both motors on, m/s
MAX_TURN = 45.0              # one motor on, degrees/s
LIGHT_PLACE = 0.0145 * np.array([math.cos(math.radians(100)), math.sin(math.radians(100))])
COMMUNICATION_RANGE = 0.1
MESSAGE_BYTES = 9


# ----------------------------------------------------------------------------- robot
@register("robot", "Kilobot")
class KilobotRobot(DifferentialDriveRobot):
    """Kilobot. It has legs instead of wheels, but moves as if it had a slow wheel at each rear leg."""

    axle_offset = LEG_OFFSET
    motors = ("KilobotMotorActuator",)

    def __init__(self, world: World, args: Args):
        if world.dims != 2:
            raise ValueError("KilobotRobot is a ground robot and needs a 2D environment")
        if "radius" not in args and "diameter" not in args:
            args.set("radius", str(RADIUS))
        super().__init__(world, args)
        self.distance_wheels = args.float("distance_wheels", DISTANCE_LEGS)


# ----------------------------------------------------------------------------- motors
@register("actuator")
class KilobotMotorActuator(Actuator):
    """Two vibration motors with powers between 0 (off) and 1. Both together move the robot
    forward at ``max_speed`` (0.01 m/s). The left one alone turns it left about its left rear leg
    at ``max_turn`` (45 degrees/s), the right one turns it right. A Kilobot cannot go backwards."""

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        if not isinstance(robot, DifferentialDriveRobot):
            raise ValueError("KilobotMotorActuator needs a KilobotRobot")
        self.max_speed = args.float("max_speed", MAX_SPEED)
        self.max_turn = np.radians(args.float("max_turn", MAX_TURN))
        self.noise = args.float("noise", 0.05)
        self.power = np.zeros((world.num_envs, world.num_robots, 2))

    def set_values(self, left: np.ndarray, right: np.ndarray) -> None:
        self.power[..., 0] = left
        self.power[..., 1] = right

    def switch_off(self, robots) -> None:
        self.power[robots] = 0

    def apply(self) -> None:
        w = self.world
        p = self.power
        if self.noise > 0:
            p = p * (1.0 + w.rng.standard_normal(p.shape) * self.noise)
        p = np.clip(p, 0.0, 1.0)
        # speeds of the two rear legs: the leg on the side of a motor running alone stays put
        turn = self.max_turn * self.robot.distance_wheels * (p[..., 0] - p[..., 1])
        forward = self.max_speed * p.min(-1)
        w.wheel[..., 0] = np.where(w.robot_active, forward + np.maximum(-turn, 0.0), 0.0)
        w.wheel[..., 1] = np.where(w.robot_active, forward + np.maximum(turn, 0.0), 0.0)


# ----------------------------------------------------------------------------- light
@register("sensor")
class KilobotLightSensor(Sensor):
    """Ambient light: (range - d) / range for the closest light, whatever its direction. The
    sensor sits near the left edge of the body, so its reading changes as the robot turns.

    ``change=1`` adds a second value: how much brighter it is than 1 second ago, from -1 to 1,
    where 1 is the gain of walking straight to the light at 1 cm/s. Kilobot programs compare
    readings like this to find a light."""

    limits = (-1.0, 1.0)

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 1.0)
        self.change = args.float("change", 0.0)
        if self.change > 0:
            self.n_values = self.nn_values = 2
            self.past = deque(maxlen=max(1, int(round(self.change / world.dt))) + 1)
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        c, s = np.cos(w.robot_ori), np.sin(w.robot_ori)
        x = w.robot_pos[..., 0] + c * LIGHT_PLACE[0] - s * LIGHT_PLACE[1]
        y = w.robot_pos[..., 1] + s * LIGHT_PLACE[0] + c * LIGHT_PLACE[1]
        d = np.hypot(x[..., None] - w.light_pos[:, None, :, 0], y[..., None] - w.light_pos[:, None, :, 1])
        d = np.where(w.light_on[:, None, :], d, np.inf).min(-1, initial=np.inf)
        bright = np.where(w.robot_active & (d < self.range), 1.0 - d / self.range, 0.0)
        if self.change > 0:
            self.past.append(bright)
            walked = MAX_SPEED * w.dt * (self.past.maxlen - 1) / self.range
            self.readings = np.stack([bright, np.clip((bright - self.past[0]) / walked, -1.0, 1.0)], -1)
        else:
            self.readings = bright[..., None]


# ----------------------------------------------------------------------------- messages
@register("actuator")
class KilobotMessageActuator(Actuator):
    """Broadcasts ``values`` (1) numbers between 0 and 1 every step, one byte each. Robots with a
    ``KilobotNeighborSensor`` hear them at the next step."""

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.values = args.int("values", 1)
        if not 1 <= self.values <= MESSAGE_BYTES:
            raise ValueError(f"KilobotMessageActuator: values must be between 1 and {MESSAGE_BYTES}")
        self.outgoing = np.zeros((world.num_envs, world.num_robots, self.values))
        self.sent = np.zeros((world.num_envs, world.num_robots, self.values))

    def switch_off(self, robots) -> None:
        self.outgoing[robots] = 0

    def apply(self) -> None:
        self.sent = np.rint(np.clip(self.outgoing, 0.0, 1.0) * 255.0) / 255.0


def _hear_neighbors_py(pos, active, reach, spread, loss, crowd, sent, n_message, out, noise):
    """[closeness of the closest robot heard, robots heard / crowd, its message...] per robot."""
    E, N = active.shape
    for e in range(E):
        for n in range(N):
            if not active[e, n]:
                continue
            heard, best, who = 0, math.inf, -1
            for j in range(N):
                if j == n or not active[e, j]:
                    continue
                dx, dy = pos[e, j, 0] - pos[e, n, 0], pos[e, j, 1] - pos[e, n, 1]
                d2 = dx * dx + dy * dy
                if d2 >= reach * reach or (loss > 0 and random(noise) < loss):
                    continue
                d = math.sqrt(d2)
                if spread > 0:
                    d += normal_pair(noise)[0] * spread
                heard += 1
                if d < best:
                    best, who = d, j
            if who >= 0:
                out[e, n, 0] = min(1.0, max(0.0, (reach - best) / reach))
                out[e, n, 1] = min(1.0, heard / crowd)
                for k in range(n_message):
                    out[e, n, 2 + k] = sent[e, who, k]


_hear_neighbors = _maybe_jit(_hear_neighbors_py)


@register("sensor", "KilobotNeighbourSensor")
class KilobotNeighborSensor(Sensor):
    """What a Kilobot learns from the messages it hears: the closeness (range - d) / range of the
    closest robot, the number of robots heard divided by ``crowd`` (10, at most 1) and the first
    ``message_values`` (0) numbers of the closest robot's message. It cannot tell directions.

    ``range`` (0.1 m, between centres), ``noise`` (0.002 m, standard deviation of the measured
    distance) and ``loss`` (0, chance that a message is lost)."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", COMMUNICATION_RANGE)
        self.noise = args.float("noise", 0.002)
        self.loss = args.float("loss", 0.0)
        self.crowd = args.float("crowd", 10.0)
        self.message_values = args.int("message_values", 0)
        self.n_values = self.nn_values = 2 + self.message_values
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        sent = np.zeros((w.num_envs, w.num_robots, 0))
        if self.message_values:
            radio = self.robot.actuator_by_type(KilobotMessageActuator)
            if radio is None or radio.values < self.message_values:
                raise ValueError(f"KilobotNeighborSensor reads {self.message_values} message values: the robot needs a "
                                 f"KilobotMessageActuator with values={self.message_values} or more")
            sent = radio.sent
        self.readings = np.zeros((w.num_envs, w.num_robots, self.n_values))
        _hear_neighbors(w.robot_pos, w.robot_active & w.robot_working, float(self.range), float(self.noise), float(self.loss),
                        float(self.crowd), sent, self.message_values, self.readings, w.noise)


# ----------------------------------------------------------------------------- network outputs
def _register_nn_outputs():
    from ..controllers.nn_io import NNOutput

    @register("nnoutput")
    class KilobotMotorNNOutput(NNOutput):
        n = 2

        def apply(self, v):
            self.actuator.set_values(v[..., 0], v[..., 1])

    @register("nnoutput")
    class KilobotMessageNNOutput(NNOutput):
        def __init__(self, actuator, args=None):
            super().__init__(actuator, args)
            self.n = actuator.values

        def apply(self, v):
            self.actuator.outgoing[:] = v

    return KilobotMotorNNOutput, KilobotMessageNNOutput


KilobotMotorNNOutput, KilobotMessageNNOutput = _register_nn_outputs()
