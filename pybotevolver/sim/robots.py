"""Robot models. A robot spec describes the (identical) robots of every world."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..config import Args
from ..registry import register, lookup
from .geometry import wrap_pi
from .kernels import move_ddr
from .world import World, FAR_AWAY

COLORS = {
    "black": (0, 0, 0), "blue": (0, 0, 1), "cyan": (0, 1, 1), "dark gray": (0.25, 0.25, 0.25),
    "darkgray": (0.25, 0.25, 0.25), "gray": (0.5, 0.5, 0.5), "green": (0, 1, 0),
    "light gray": (0.75, 0.75, 0.75), "lightgray": (0.75, 0.75, 0.75), "magenta": (1, 0, 1),
    "magneta": (1, 0, 1), "orange": (1, 0.784, 0), "pink": (1, 0.686, 0.686), "red": (1, 0, 0),
    "white": (1, 1, 1), "yellow": (1, 1, 0),
}


class Robot:
    """Base robot: circular body, sensors and actuators, no locomotion."""

    #: the actuators that move it, which an experiment written in Python need not name
    motors: tuple = ()

    def __init__(self, world: World, args: Args):
        self.world = world
        self.args = args
        radius = args.float("radius", 0.05)
        diameter = args.float("diameter", radius * 2)
        if diameter != radius * 2:
            radius = diameter / 2
        self.radius = radius
        self.diameter = diameter
        self.x = args.float("x", 0.0)
        self.y = args.float("y", 0.0)
        self.orientation = np.radians(args.float("orientation", 0.0))
        self.color = COLORS.get((args.str("color", "black") or "black").lower(), (0, 0, 0))
        self.team = args.int("team", 1)
        self.ignore_disabled_sensors = args.bool("ignore_disabled_sensors")
        self.special_wall_collisions = args.bool("special_wall_collisions")
        self.ignore_robot_collisions = args.bool("ignore_robot_collisions")
        self.sensors: List = []
        self.actuators: List = []

        # number of robots per world (with the Java randomisation options)
        n = args.int("num_robots", 1)
        variable = args.bool("variable_number")
        randomize_number = args.str("randomize_number")
        randomize = args.int("randomize", 0)
        if randomize_number:
            choices = [int(x) for x in randomize_number.split(",") if x]
            n_max = max(choices)
        else:
            n_max = n + max(randomize, 0)
        world.allocate_robots(n_max, radius)
        counts = np.full(world.num_envs, n, dtype=np.int64)
        if variable or randomize_number or randomize:
            u = world.per_world_uniform(2)
            if variable:
                counts = (u[:, 0] * n).astype(np.int64) + 1
            if randomize_number:
                counts = np.asarray(choices)[(u[:, 0] * len(choices)).astype(np.int64)]
            if randomize:
                counts = counts + (u[:, 1] * randomize * 2).astype(np.int64) - randomize
        counts = np.clip(counts, 0, n_max)
        world.robot_active = np.arange(n_max)[None, :] < counts[:, None]
        self.reset_positions()

    def reset_positions(self) -> None:
        w = self.world
        w.robot_pos[:] = (self.x, self.y)
        w.robot_ori[:] = self.orientation
        w.robot_pos[~w.robot_active] = FAR_AWAY
        w.body_color[:] = self.color
        w.robot_team[:] = self.team
        w.carrying[:] = -1
        w.wheel[:] = 0
        w.stop_timestep[:] = 0

    # --------------------------------------------------------------- composition
    def build_components(self) -> None:
        from .sensors import Sensor
        from .actuators import Actuator
        sensors = self.args.sub("sensors")
        if sensors is not None:
            for name in sensors:
                sargs = sensors.sub(name)
                cls = lookup("sensor", sargs.classname() or name)
                self.sensors.append(cls(self.world, self, sargs.int("id", 0), sargs))
        actuators = self.args.sub("actuators")
        if actuators is not None:
            for name in actuators:
                aargs = actuators.sub(name)
                cls = lookup("actuator", aargs.classname() or name)
                self.actuators.append(cls(self.world, self, aargs.int("id", 0), aargs))

    def sensor_with_id(self, sid: int):
        for s in self.sensors:
            if s.id == sid:
                return s
        raise KeyError(f"Cannot find sensor with id {sid} ({len(self.sensors)} sensors available)")

    def actuator_with_id(self, aid: int):
        for a in self.actuators:
            if a.id == aid:
                return a
        raise KeyError(f"Cannot find actuator with id {aid} ({len(self.actuators)} actuators available)")

    def sensor_by_type(self, cls):
        for s in self.sensors:
            if type(s) is cls:
                return s
        return None

    def actuator_by_type(self, cls):
        for a in self.actuators:
            if type(a) is cls:
                return a
        return None

    # --------------------------------------------------------------- simulation
    def update_sensors(self) -> None:
        for s in self.sensors:
            if not self.ignore_disabled_sensors or s.enabled:
                s.update()

    def move(self) -> None:
        pass

    def halt(self, mask: np.ndarray) -> None:
        """Stop the robots in ``mask`` (worlds, robots): they have broken down."""
        self.world.wheel[mask] = 0

    def update_actuators(self) -> None:
        self.move()
        for a in self.actuators:
            a.apply()


@register("robot")
class DifferentialDriveRobot(Robot):
    """A round robot with two wheels."""

    motors = ("TwoWheelActuator",)
    #: default ``max_speed`` of the TwoWheelActuator, m/s
    max_wheel_speed = 0.1
    #: how far the wheel axle sits behind the centre of the body, in metres
    axle_offset = 0.0

    def __init__(self, world: World, args: Args):
        super().__init__(world, args)
        self.wheel_diameter = 0.05
        self.distance_wheels = args.float("distance_wheels", self.diameter)
        self.axle_offset = args.float("axle_offset", self.axle_offset)

    def move(self) -> None:
        w = self.world
        k = self.axle_offset
        before = w.robot_ori.copy() if k else None
        move_ddr(w.robot_pos, w.robot_ori, w.wheel, w.stop_timestep, w.robot_active, float(w.dt),
                 float(self.distance_wheels))
        if k:  # the robot turns about its axle, so the body centre swings around it
            w.robot_pos[..., 0] += k * (np.cos(w.robot_ori) - np.cos(before))
            w.robot_pos[..., 1] += k * (np.sin(w.robot_ori) - np.sin(before))

    def set_wheel_speed(self, left: np.ndarray, right: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        w = self.world
        if mask is None:
            w.wheel[..., 0] = left
            w.wheel[..., 1] = right
        else:
            w.wheel[..., 0] = np.where(mask, left, w.wheel[..., 0])
            w.wheel[..., 1] = np.where(mask, right, w.wheel[..., 1])


def create_robot(world: World, args: Args) -> Robot:
    cls = lookup("robot", args.classname() or "DifferentialDriveRobot")
    robot = cls(world, args)
    robot.build_components()
    return robot
