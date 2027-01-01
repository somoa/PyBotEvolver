"""e-puck2, the standard robot of swarm robotics research and teaching, for planar worlds.

* ``EPuck2Robot``: a two-wheeled robot with the size, wheel base and speed of an e-puck2.
* ``EPuckProximitySensor``: the eight infrared sensors around it.
* ``EPuckDistanceSensor``: the long-range (time-of-flight) distance sensor at its front.
* ``EPuckLightSensor``: the ambient light the infrared sensors also measure.

It drives with the ordinary ``TwoWheelActuator`` and takes every other sensor and actuator too.
Size, speed and ranges are GCtronic's (https://www.gctronic.com/doc/index.php/e-puck2). The places
of the infrared sensors follow the e-puck model of the Enki simulator
(https://github.com/enki-community/enki).
"""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from .robots import DifferentialDriveRobot
from .sensors import Sensor
from .thymio import ThymioProximitySensor
from .world import World

RADIUS = 0.035
DISTANCE_WHEELS = 0.053
MAX_SPEED = 0.154


@register("robot", "EPuck2", "EPuckRobot", "EPuck")
class EPuck2Robot(DifferentialDriveRobot):
    """e-puck2: a disc 7 cm wide that turns about its centre."""

    max_wheel_speed = MAX_SPEED

    def __init__(self, world: World, args: Args):
        if world.dims != 2:
            raise ValueError("EPuck2Robot is a ground robot and needs a 2D environment")
        if "radius" not in args and "diameter" not in args:
            args.set("radius", str(RADIUS))
        super().__init__(world, args)
        self.distance_wheels = args.float("distance_wheels", DISTANCE_WHEELS)


@register("sensor", "EPuck2ProximitySensor")
class EPuckProximitySensor(ThymioProximitySensor):
    """The eight infrared sensors of an e-puck, in the order of the real robot's ``prox0`` to
    ``prox7``: clockwise from the front right to the front left. They see walls, other robots and
    prey that nobody carries, with the same closeness value as the other cone sensors."""

    RANGE, OPENING = 0.06, 30.0
    ANGLES = np.radians([-18.0, -45.0, -90.0, -142.0, 142.0, 90.0, 45.0, 18.0])
    PLACES = np.array([(0.0335, -0.0105), (0.023, -0.026), (0.0, -0.033), (-0.030, -0.018),
                       (-0.030, 0.018), (0.0, 0.033), (0.023, 0.026), (0.0335, 0.0105)])


@register("sensor", "EPuck2DistanceSensor")
class EPuckDistanceSensor(ThymioProximitySensor):
    """The time-of-flight sensor at the front of an e-puck2: one value for the closest wall,
    robot or free prey ahead, up to 2 m away. The 25 degree opening is the VL53L0X chip's."""

    RANGE, OPENING = 2.0, 25.0
    ANGLES = np.zeros(1)
    PLACES = np.array([(RADIUS, 0.0)])


@register("sensor", "EPuck2LightSensor")
class EPuckLightSensor(Sensor):
    """The ambient light at the eight infrared sensors, in the same order: 1 for the sensor that
    gets the most light, 0 for the one that gets the least, the others in between. All are 0 when
    every light is further than ``range`` (2 m) from the robot.

    Real sensors give raw numbers that depend on the lamp and the room. Comparing the sensors with
    each other leaves only where the light comes from, which needs no calibration. A sensor
    gets light from its front half, in proportion to the cosine of the angle and to 1 / d^2.
    Walls and robots cast no shadows."""

    def __init__(self, world: World, robot, sid: int, args: Args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 2.0)
        self.angles = EPuckProximitySensor.ANGLES
        self.n_values = self.nn_values = len(self.angles)
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        d = w.light_pos[:, None, :, :] - w.robot_pos[:, :, None, :]                  # (E, N, L, 2)
        dist = np.hypot(d[..., 0], d[..., 1])
        seen = w.light_on[:, None, :] & (dist < self.range) & w.robot_active[..., None]
        facing = np.cos(np.arctan2(d[..., 1], d[..., 0])[..., None] - w.robot_ori[..., None, None] - self.angles)
        power = np.where(seen, 1 / np.maximum(dist, w.robot_radius) ** 2, 0.0)
        light = (np.maximum(facing, 0) * power[..., None]).sum(2)                     # (E, N, 8)
        low, high = light.min(-1, keepdims=True), light.max(-1, keepdims=True)
        self.readings = (light - low) / np.where(high > low, high - low, 1.0)
