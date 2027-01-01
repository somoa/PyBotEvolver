"""Thymio II, the small educational robot, for planar worlds.

* ``Thymio2Robot``: a two-wheeled robot with the size, wheel base and speed of a Thymio II.
* ``ThymioProximitySensor``: its seven horizontal infrared sensors.
* ``ThymioGroundSensor``: its two ground sensors.

It drives with the ordinary ``TwoWheelActuator`` and takes every other sensor and actuator too.
Dimensions, sensor places and top speed follow the Thymio II model of the Enki simulator
(https://github.com/enki-community/enki), which measures from the middle of the wheel axle. Here
they are measured from the centre of the body, which is ``AXLE_OFFSET`` ahead of the axle.
"""
from __future__ import annotations

import math

import numpy as np

from ..config import Args
from ..registry import register
from .kernels import EDGE, _box_gap, _maybe_jit
from .robots import DifferentialDriveRobot
from .sensors import ConeTypeSensor, Sensor
from .world import World

RADIUS = 0.055
AXLE_OFFSET = 0.025
DISTANCE_WHEELS = 0.094
MAX_SPEED = 0.166


# ----------------------------------------------------------------------------- robot
@register("robot", "Thymio2", "ThymioRobot", "Thymio")
class Thymio2Robot(DifferentialDriveRobot):
    """Thymio II. The body is a disc as wide as the robot, and the wheels sit behind its centre."""

    max_wheel_speed = MAX_SPEED
    axle_offset = AXLE_OFFSET

    def __init__(self, world: World, args: Args):
        if world.dims != 2:
            raise ValueError("Thymio2Robot is a ground robot and needs a 2D environment")
        if "radius" not in args and "diameter" not in args:
            args.set("radius", str(RADIUS))
        super().__init__(world, args)
        self.distance_wheels = args.float("distance_wheels", DISTANCE_WHEELS)


# ----------------------------------------------------------------------------- sensors
def _ray_disc_py(x, y, dx, dy, cx, cy, r):
    """Distance along the ray (unit direction) to a disc: 0 from inside it, inf if missed."""
    fx, fy = cx - x, cy - y
    d2 = fx * fx + fy * fy
    if d2 <= r * r:
        return 0.0
    along = fx * dx + fy * dy
    if along <= 0:
        return math.inf
    h2 = r * r - (d2 - along * along)
    return along - math.sqrt(h2) if h2 >= 0 else math.inf


_ray_disc = _maybe_jit(_ray_disc_py)


def _ray_box_py(x, y, dx, dy, x0, x1, y0, y1):
    """Distance along the ray to an axis-aligned box: 0 from inside it, inf if missed."""
    near, far = 0.0, math.inf
    for p, d, lo, hi in ((x, dx, x0, x1), (y, dy, y0, y1)):
        if d == 0:
            if p < lo or p > hi:
                return math.inf
            continue
        a, b = (lo - p) / d, (hi - p) / d
        near, far = max(near, min(a, b)), min(far, max(a, b))
    return near if near <= far else math.inf


_ray_box = _maybe_jit(_ray_box_py)


def _proximity_py(pos, ori, active, robot_radius, places, angles, reach, opening, rays,
                  prey_pos, prey_seen, prey_radius, walls, wall_active, out):
    """(range - d) / range for the closest wall, robot or prey hit by the rays of each sensor. First
    finds the bodies close enough to be seen at all; with none of them around every reading is 0."""
    E, N = ori.shape
    P, W = prey_seen.shape[1], walls.shape[1]
    discs, boxes = np.empty((N + P, 3)), np.empty((W, 4))
    arm = 0.0                                    # how far the sensors are from the centre of the robot
    for k in range(places.shape[0]):
        arm = max(arm, math.sqrt(places[k, 0] ** 2 + places[k, 1] ** 2))
    arm += EDGE
    for e in range(E):
        r = reach[e]
        for n in range(N):
            if not active[e, n] or r <= 0:
                continue
            px, py, n_discs, n_boxes = pos[e, n, 0], pos[e, n, 1], 0, 0
            for j in range(N + P):
                if j < N:
                    if j == n or not active[e, j]:
                        continue
                    bx, by, br = pos[e, j, 0], pos[e, j, 1], robot_radius
                else:
                    if not prey_seen[e, j - N]:
                        continue
                    bx, by, br = prey_pos[e, j - N, 0], prey_pos[e, j - N, 1], prey_radius
                if (bx - px) ** 2 + (by - py) ** 2 <= (r + arm + br) ** 2:
                    discs[n_discs, 0], discs[n_discs, 1], discs[n_discs, 2] = bx, by, br
                    n_discs += 1
            for j in range(W):
                if wall_active[e, j] and _box_gap(px, py, walls[e, j, 0], walls[e, j, 1], walls[e, j, 2],
                                                  walls[e, j, 3]) <= r + arm:
                    hw, hh = walls[e, j, 2] / 2, walls[e, j, 3] / 2
                    boxes[n_boxes, 0], boxes[n_boxes, 1] = walls[e, j, 0] - hw, walls[e, j, 0] + hw
                    boxes[n_boxes, 2], boxes[n_boxes, 3] = walls[e, j, 1] - hh, walls[e, j, 1] + hh
                    n_boxes += 1
            if n_discs + n_boxes == 0:
                out[e, n, :] = 0.0
                continue
            c, s = math.cos(ori[e, n]), math.sin(ori[e, n])
            for k in range(angles.shape[0]):
                x = pos[e, n, 0] + c * places[k, 0] - s * places[k, 1]
                y = pos[e, n, 1] + s * places[k, 0] + c * places[k, 1]
                best = r
                for q in range(rays):
                    a = ori[e, n] + angles[k] + opening[e] * (q / (rays - 1) - 0.5)
                    dx, dy = math.cos(a), math.sin(a)
                    for j in range(n_discs):
                        best = min(best, _ray_disc(x, y, dx, dy, discs[j, 0], discs[j, 1], discs[j, 2]))
                    for j in range(n_boxes):
                        best = min(best, _ray_box(x, y, dx, dy, boxes[j, 0], boxes[j, 1], boxes[j, 2], boxes[j, 3]))
                out[e, n, k] = (r - best) / r


_proximity = _maybe_jit(_proximity_py)


@register("sensor", "Thymio2ProximitySensor")
class ThymioProximitySensor(ConeTypeSensor):
    """The seven infrared sensors of a Thymio II, in the order of its ``prox.horizontal``: five at
    the front from left to right, then back left and back right. They see walls, other robots and
    prey that nobody carries, with the same closeness value as the other cone sensors.

    Subclasses model other robots' sensors with their own places, angles and defaults."""

    RANGE, OPENING = 0.14, 30.0  # defaults, in metres and degrees
    ANGLES = np.radians([40.0, 20.0, 0.0, -20.0, -40.0, 180.0, 180.0])
    PLACES = np.array([(0.0620, 0.0485), (0.0750, 0.0255), (0.0795, 0.0), (0.0750, -0.0255), (0.0620, -0.0485),
                       (-0.0295, 0.0295), (-0.0295, -0.0295)]) - (AXLE_OFFSET, 0.0)

    def __init__(self, world: World, robot, sid: int, args: Args):
        if world.dims != 2:
            raise ValueError(f"{type(self).__name__} needs a 2D environment")
        for key, value in (("range", self.RANGE), ("angle", self.OPENING)):
            if key not in args:
                args.set(key, value)
        super().__init__(world, robot, sid, args)
        self.angles = self.ANGLES
        self.n_values = self.nn_values = len(self.ANGLES)
        self.rays = max(3, args.int("num_rays", 5) | 1)  # odd, so that one points straight ahead
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        self.readings = np.zeros((w.num_envs, w.num_robots, self.n_values))
        _proximity(w.robot_pos, w.robot_ori, w.robot_active, float(w.robot_radius), self.PLACES, self.angles,
                   self.range, self.opening, self.rays, w.prey_pos, w.prey_enabled, float(w.prey_radius),
                   w.walls, w.wall_active, self.readings)


@register("sensor", "Thymio2GroundSensor")
class ThymioGroundSensor(Sensor):
    """The two ground sensors under the front of a Thymio II (left, right): 1 over a nest, else 0."""

    PLACES = np.array([(0.072, 0.0115), (0.072, -0.0115)]) - (AXLE_OFFSET, 0.0)
    on_off = True

    def __init__(self, world: World, robot, sid: int, args: Args):
        super().__init__(world, robot, sid, args)
        self.n_values = self.nn_values = 2
        self.readings = np.zeros((world.num_envs, world.num_robots, 2))

    def update(self) -> None:
        w = self.world
        c, s = np.cos(w.robot_ori)[..., None], np.sin(w.robot_ori)[..., None]
        fwd, left = self.PLACES[:, 0], self.PLACES[:, 1]
        x = w.robot_pos[..., 0, None] + c * fwd - s * left                     # (E, N, 2)
        y = w.robot_pos[..., 1, None] + s * fwd + c * left
        d = np.hypot(x[..., None] - w.nest_pos[:, None, None, :, 0], y[..., None] - w.nest_pos[:, None, None, :, 1])
        self.readings = (d < w.nest_radius[:, None, None, :]).any(-1).astype(float)
