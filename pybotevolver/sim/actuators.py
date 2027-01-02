"""Robot actuators, vectorised over worlds (E) and robots (N)."""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from .kernels import two_wheel_apply, prey_picker_apply
from .world import World

OFF, PICK, DROP = 0, 1, 2


class Actuator:
    def __init__(self, world: World, robot, aid: int, args: Args):
        self.world = world
        self.robot = robot
        self.id = aid
        self.args = args

    def apply(self) -> None:
        pass

    def switch_off(self, robots: np.ndarray) -> None:
        """Forget the commands of the robots (E, N) that have broken down. Called before ``apply``."""

    def number_extra_parameters(self) -> int:
        return 0

    def set_extra_parameters(self, params: np.ndarray) -> None:
        pass


@register("actuator")
class TwoWheelActuator(Actuator):
    NOISESTDEV = 0.05

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.max_speed = args.float("max_speed", getattr(robot, "max_wheel_speed", 0.1))
        self.noise = args.float("noise", self.NOISESTDEV)
        self.speed = np.zeros((world.num_envs, world.num_robots, 2))

    def set_wheel_values(self, left: np.ndarray, right: np.ndarray) -> None:
        """NN values in [0,1] -> wheel speeds in [-max_speed, max_speed]."""
        self.speed[..., 0] = (left - 0.5) * self.max_speed * 2.0
        self.speed[..., 1] = (right - 0.5) * self.max_speed * 2.0

    def switch_off(self, robots) -> None:
        self.speed[robots] = 0

    def apply(self) -> None:
        w = self.world
        two_wheel_apply(self.speed, w.wheel, float(self.max_speed), float(self.noise), w.robot_active, w.noise)


@register("actuator")
class PreyPickerActuator(Actuator):
    NOISESTDEV = 0.05

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.max_pick_distance = args.float("max_pick_distance", 0.1)
        self.stop_robot = not args.flag_is_false("stop_robot")
        self.status = np.zeros((world.num_envs, world.num_robots), dtype=np.int8)
        self.num_drops = np.zeros(world.num_envs, dtype=np.int64)

    def switch_off(self, robots) -> None:
        self.status[robots] = OFF

    def apply(self) -> None:
        w = self.world
        if w.dims == 3:
            from .kernels3d import prey_picker3d
            prey_picker3d(self.status, w.carrying, w.prey_carrier, w.prey_pos, w.prey_z, w.prey_active,
                          w.robot_pos, w.robot_z, w.robot_active, w.thrust, float(w.robot_radius),
                          float(self.max_pick_distance), bool(self.stop_robot), float(self.NOISESTDEV),
                          self.num_drops, w.noise)
            return
        prey_picker_apply(self.status, w.carrying, w.prey_carrier, w.prey_pos, w.prey_active, w.robot_pos,
                          w.robot_ori, w.robot_active, w.wheel, float(w.robot_radius), float(w.prey_radius),
                          float(self.max_pick_distance), bool(self.stop_robot), float(self.NOISESTDEV),
                          self.num_drops, w.java_math, w.noise)


@register("actuator")
class RobotColorActuator(Actuator):
    PALETTE = np.array([
        (0, 0, 0),        # black
        (0, 1, 0),        # green
        (1, 0, 0),        # red
        (0, 0, 1),        # blue
        (0.75, 0.75, 0.75),
        (0.25, 0.25, 0.25),
        (1, 1, 0),
    ], dtype=float)
    BLACK, GREEN, RED, BLUE, LIGHT_GRAY, DARK_GRAY, YELLOW = range(7)

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.color = np.zeros((world.num_envs, world.num_robots), dtype=np.int64)

    def switch_off(self, robots) -> None:
        self.color[robots] = self.BLACK

    def apply(self) -> None:
        self.world.body_color[:] = self.PALETTE[self.color]


@register("actuator")
class RobotRGBColorActuator(Actuator):
    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        mode = (args.str("mode", "rgb") or "rgb").lower()
        self.control = [c in mode for c in "rgb"]
        if not any(self.control):
            raise ValueError(f"RobotRGBColorActuator: invalid mode {mode!r}")
        self.rgb = np.zeros((world.num_envs, world.num_robots, 3))

    def switch_off(self, robots) -> None:
        self.rgb[robots] = 0

    def apply(self) -> None:
        self.world.body_color[:] = self.rgb
