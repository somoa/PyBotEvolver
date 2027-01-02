"""Robot sensors, vectorised over worlds (E) and robots (N).

Each sensor's :meth:`update` fills ``self.readings`` with shape (E, N, n_values).
Semantics follow the JBotSim classes of the same name.
"""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from .geometry import wrap_pi, wall_edges, segment_intersection, pairwise_distances
from .kernels import light_max, wall_rays_nb
from .world import World


class Sensor:
    #: number of values a plain SensorNNInput reads from this sensor
    nn_values = 1
    #: smallest and largest possible reading, or None (used by ``--variation``)
    limits = (0.0, 1.0)
    #: True for sensors that only say yes or no, which cannot read a little high or low
    on_off = False

    def __init__(self, world: World, robot, sid: int, args: Args):
        self.world = world
        self.robot = robot
        self.id = sid
        self.args = args
        self.enabled = False
        self.n_values = 1
        self.readings = np.zeros((world.num_envs, world.num_robots, 1))

    def update(self) -> None:
        pass

    # evolvable parameters appended to the genome (ConeTypeSensor evolvable range/angle)
    def number_extra_parameters(self) -> int:
        return 0

    def set_extra_parameters(self, params: np.ndarray) -> None:
        pass

    def reading(self) -> np.ndarray:
        return self.readings


class ConeTypeSensor(Sensor):
    """Sensors with ``num_sensors`` cones spread around the robot."""

    #: whether the sensor has real cones in 3D worlds, one for each of ``elevations``. The others look
    #: at the world from above.
    cones3d = True

    def __init__(self, world: World, robot, sid: int, args: Args):
        super().__init__(world, robot, sid, args)
        n = args.int("num_sensors", 1)
        self.initial_range = args.float("range", 1.0)
        self.initial_opening = np.radians(args.float("angle", 90.0))
        E = world.num_envs
        self.range = np.full(E, self.initial_range)
        self.cutoff = self.range.copy()
        self.opening = np.full(E, self.initial_opening)
        self.evolvable_range = args.bool("evolvable_range") or args.bool("evolvable")
        self.evolvable_angle = args.bool("evolvable_angle") or args.bool("evolvable")
        position = args.float("force_sensor_position", -1.0)
        eyes_angle = args.int("eyes_angle", 15)
        if args.bool("eyes"):
            angles = np.radians([eyes_angle, 360 - eyes_angle])
        elif args.bool("eyesfront&back"):
            angles = np.radians([0.0, 180.0])
        elif args.bool("epuck_sensors_position"):
            angles = np.radians([17.0, 90.0, 270.0, 343.0])
        elif position < 0:
            angles = np.arange(n) * (2 * np.pi / n)
        else:
            angles = np.radians([position])
        self.angles = np.asarray(angles, dtype=float)
        self.n_values = self.nn_values = n = len(self.angles)
        # 3D worlds: every azimuth gets one cone per elevation (degrees, e.g. elevations=(-45,0,45))
        self.elevations = np.radians(args.floats("elevations") or [0.0]) if world.dims == 3 and self.cones3d else np.zeros(1)
        if world.dims == 3:
            k = len(self.elevations)
            self.az3d = np.repeat(self.angles, k)
            self.el3d = np.tile(self.elevations, len(self.angles))
            n = len(self.az3d)
            self.n_values = n
            self.nn_values = n
        self.readings = np.zeros((E, world.num_robots, n))

    def number_extra_parameters(self) -> int:
        return int(self.evolvable_range) + int(self.evolvable_angle)

    def set_extra_parameters(self, params: np.ndarray) -> None:
        # params: (E, k) in [-10, 10] -> scale to [0, 1] * initial value
        i = 0
        if self.evolvable_range:
            self.range = (params[:, i] + 10.0) / 20.0 * self.initial_range
            self.cutoff = self.range.copy()
            i += 1
        if self.evolvable_angle:
            self.opening = (params[:, i] + 10.0) / 20.0 * self.initial_opening

    # helpers ---------------------------------------------------------------------------
    def _sensor_orientations(self) -> np.ndarray:
        return self.world.robot_ori[:, :, None] + self.angles[None, None, :]  # (E,N,S)

    def light_contributions(self, targets: np.ndarray, valid: np.ndarray, half_opening=None) -> np.ndarray:
        """LightTypeSensor contribution (range - d)/range of every target, maxed per cone.

        targets: (E, T, 2) or (E, N, T, 2); valid: matching (E, T) / (E, N, T) mask.
        Returns (E, N, S, T) contributions (before the max) to let callers inspect them.
        """
        w = self.world
        pos = w.robot_pos
        if targets.ndim == 3:
            d = targets[:, None, :, :] - pos[:, :, None, :]
            valid = np.broadcast_to(valid[:, None, :], d.shape[:-1])
        else:
            d = targets - pos[:, :, None, :]
        dist = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)  # (E,N,T)
        ang = np.arctan2(d[..., 1], d[..., 0])
        diff = wrap_pi(self._sensor_orientations()[..., None] - ang[:, :, None, :])  # (E,N,S,T)
        if half_opening is None:
            half_opening = self.opening / 2.0
        ho = half_opening[:, None, None, None]
        rng = self.range[:, None, None, None]
        inside = ((dist[:, :, None, :] < self.cutoff[:, None, None, None]) & (diff < ho) & (diff > -ho)
                  & valid[:, :, None, :])
        return np.where(inside, (rng - dist[:, :, None, :]) / rng, 0.0)

    def targets_z(self):
        """3D: (z (E,T), radius (E,T) or None) of the targets returned by ``targets``."""
        return np.zeros(self.targets()[0].shape[:2]), None

    def _max_light(self, targets: np.ndarray, valid: np.ndarray) -> None:
        w = self.world
        if w.dims == 3:
            from .kernels3d import cone3d_max
            tz, trad = self.targets_z()
            self.readings = cone3d_max(w.robot_pos, w.robot_z, w.robot_ori, w.robot_active, self.az3d, self.el3d,
                                       self.range, self.cutoff, self.opening / 2.0, targets, tz, trad, valid)
            return
        self.readings = light_max(w.robot_pos, w.robot_ori, w.robot_active, self.angles, self.range,
                                  self.cutoff, self.opening / 2.0, targets, valid, w.java_math)


@register("sensor")
class LightTypeSensor(ConeTypeSensor):
    """Senses light poles."""

    def targets(self):
        w = self.world
        return w.light_pos, w.light_on

    def update(self) -> None:
        self._max_light(*self.targets())


@register("sensor", "SimplePreySensor")
class PreySensor(LightTypeSensor):
    def targets(self):
        w = self.world
        return w.prey_pos, w.prey_enabled

    def targets_z(self):
        return self.world.prey_z, None


@register("sensor", "SimpleNestSensor")
class NestSensor(LightTypeSensor):
    def targets(self):
        w = self.world
        return w.nest_pos, np.ones(w.nest_pos.shape[:2], dtype=bool)

    def targets_z(self):
        return self.world.nest_z, None


@register("sensor")
class TeamNestSensor(LightTypeSensor):
    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.enemy = (args.str("nest", "self") or "self") == "enemy"

    def targets(self):
        w = self.world
        team = w.robot_team if not self.enemy else (w.robot_team % 2) + 1  # (E,N)
        valid = w.nest_team[None, None, :] == team[:, :, None]  # (E,N,K)
        return w.nest_pos, valid

    def targets_z(self):
        return self.world.nest_z, None


@register("sensor")
class RobotSensor(LightTypeSensor):
    def targets(self):
        w = self.world
        valid = w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
        return w.robot_pos, valid

    def targets_z(self):
        return self.world.robot_z, None


@register("sensor")
class RobotRGBColorSensor(ConeTypeSensor):
    NOISESTDEV = 0.05
    cones3d = False

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        mode = (args.str("mode", "r") or "r").lower()
        self.detect = [c in mode for c in "rgb"]
        self.slices = self.n_values
        self.n_values = self.slices * (1 + sum(self.detect))
        self.nn_values = self.n_values
        self.readings = np.zeros((world.num_envs, world.num_robots, self.n_values))

    def update(self) -> None:
        w = self.world
        tgt = np.broadcast_to(w.robot_pos[:, None, :, :], (w.num_envs, w.num_robots, w.num_robots, 2))
        valid = w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
        # the Java sensor halves the opening angle and then compares with +-opening
        c = self.light_contributions(tgt, valid, half_opening=self.opening / 2.0)
        c = c * (1 + w.rng.standard_normal(c.shape) * self.NOISESTDEV)
        best = c.argmax(axis=-1)  # (E,N,S)
        dist = np.take_along_axis(c, best[..., None], -1)[..., 0]
        dist = np.maximum(dist, 0.0)
        out = [dist]
        e_idx = np.arange(w.num_envs)[:, None, None]
        colors = w.body_color[e_idx, best]  # (E,N,S,3)
        for ch, on in enumerate(self.detect):
            if on:
                out.append(np.where(dist > 0, colors[..., ch], 0.0))
        self.readings = np.concatenate(out, axis=-1)


@register("sensor")
class WallRaySensor(ConeTypeSensor):
    cones3d = False

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        rays = args.int("num_rays", 7)
        if rays % 2 == 0:
            rays += 1
        self.rays = rays
        self.cutoff_angle = np.radians(args.float("cutoff_angle", 90.0))

    def update(self) -> None:
        w = self.world
        E, N, S, R = w.num_envs, w.num_robots, len(self.angles), self.rays
        if w.walls.shape[1] == 0:
            self.readings = np.zeros((E, N, S))
            return
        if wall_rays_nb is not None:
            self.readings = np.zeros((E, N, S))
            wall_rays_nb(w.robot_pos, w.robot_ori, self.angles, float(w.robot_radius), self.range, self.opening, R,
                         float(self.cutoff_angle), w.walls, w.wall_active, self.readings)
            return
        ori = self._sensor_orientations()  # (E,N,S)
        r = w.robot_radius
        spos = w.robot_pos[:, :, None, :] + r * np.stack([np.cos(ori), np.sin(ori)], -1)  # (E,N,S,2)
        alpha = self.opening / (R - 1)
        ray_ang = (ori[..., None] - (self.opening / 2)[:, None, None, None]
                   + alpha[:, None, None, None] * np.arange(R))  # (E,N,S,R)
        length = (self.range * 5)[:, None, None, None]
        rdir = np.stack([np.cos(ray_ang), np.sin(ray_ang)], -1) * length[..., None]  # (E,N,S,R,2)
        p1 = spos[:, :, :, None, :]
        p2 = p1 + rdir
        e1, e2, normals = wall_edges(w.walls)  # (E,W,4,2)
        # broadcast to (E,N,S,R,W,4,2)
        P1 = p1[:, :, :, :, None, None, :]
        P2 = p2[:, :, :, :, None, None, :]
        E1 = e1[:, None, None, None]
        E2 = e2[:, None, None, None]
        NRM = normals[:, None, None, None]
        D = rdir[:, :, :, :, None, None, :]
        dot = np.sum(NRM * D, -1)
        hit, ua = segment_intersection(P1, P2, E1, E2)
        # reflection angle check (angle between ray and edge normal, minus pi)
        cosang = dot / (np.linalg.norm(NRM, axis=-1) * np.linalg.norm(D, axis=-1) + 1e-300)
        refl = np.arccos(np.clip(cosang, -1, 1)) - np.pi
        hit &= (dot < 0) & (np.abs(refl) < self.cutoff_angle)
        hit &= w.wall_active[:, None, None, None, :, None]
        dist = ua * length[..., None, None]
        dist = np.where(hit, dist, np.inf).min(axis=(-1, -2))  # (E,N,S,R)
        rng = self.range[:, None, None, None]
        val = np.where(dist < rng, (rng - dist) / rng, 0.0)
        self.readings = val.mean(axis=-1)


@register("sensor")
class PreyCarriedSensor(Sensor):
    on_off = True

    def update(self) -> None:
        self.readings = (self.world.carrying >= 0).astype(float)[..., None]


@register("sensor")
class InNestSensor(Sensor):
    on_off = True

    def update(self) -> None:
        w = self.world
        if w.nest_pos.shape[1] == 0:
            self.readings = np.zeros((w.num_envs, w.num_robots, 1))
            return
        d = pairwise_distances(w.robot_pos, w.nest_pos, w.java_math)
        if w.dims == 3:
            d = np.sqrt(d ** 2 + (w.robot_z[:, :, None] - w.nest_z[:, None, :]) ** 2)
        self.readings = (d < w.nest_radius[:, None, :]).any(-1).astype(float)[..., None]


@register("sensor")
class CompassSensor(Sensor):
    def update(self) -> None:
        o = np.mod(self.world.robot_ori, 2 * np.pi)
        self.readings = (o / (2 * np.pi))[..., None]


@register("sensor")
class PositionSensor(Sensor):
    limits = None

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.n_values = 2

    def update(self) -> None:
        self.readings = self.world.robot_pos.copy()


@register("sensor")
class NearRobotSensor(Sensor):
    on_off = True

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 1.0)
        self.turn_off = args.int("turn_off", 1) == 1
        self.seen = np.zeros((world.num_envs, world.num_robots), dtype=bool)
        self.previous = np.zeros((world.num_envs, world.num_robots))

    def update(self) -> None:
        w = self.world
        d = pairwise_distances(w.robot_pos, w.robot_pos, w.java_math)
        if w.dims == 3:
            d = np.sqrt(d ** 2 + (w.robot_z[:, :, None] - w.robot_z[:, None, :]) ** 2)
        near = (d < self.range) & w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
        value = near.any(-1).astype(float)
        if self.turn_off:
            off = (self.previous == 0) & self.seen
            value = np.where(off, 0.0, value)
            self.previous = np.where(off, self.previous, value)
            self.seen |= (value > 0) & ~off
        self.readings = value[..., None]


@register("sensor")
class DoubleParameterSensor(Sensor):
    """Constant per-robot parameter (``value=``), kept for configuration compatibility."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.readings = np.full((world.num_envs, world.num_robots, 1), args.float("value", 0.0))
