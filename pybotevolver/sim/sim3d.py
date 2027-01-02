"""3D worlds: flying robots, altitude, spherical obstacles and 3D tasks.

A 3D environment sets ``world.dims = 3``. Positions keep their (x, y) arrays and gain a
``z`` array, so the planar components still work on the horizontal projection while
the cone sensors (Prey, Nest, Robot, Light) switch to true 3D cones: each azimuth of
``num_sensors`` gets one cone per entry of ``elevations=(-45,0,45)``.

Components added here:

* ``MultirotorRobot``: a flying robot that moves forward, turns and climbs.
* ``MultirotorActuator`` / ``MultirotorNNOutput``: forward speed, yaw rate and climb rate.
* ``ObstacleSensor`` (3D cones on obstacle surfaces) and ``AltitudeSensor`` (floor and ceiling).
* ``AerialForageEnvironment``: collect prey floating in the air and bring them to a nest sphere.
* ``Navigation3DEnvironment``: fly through a field of floating obstacles to a target sphere.
* ``Navigation3DEvaluationFunction`` for the navigation task (foraging uses ``ForagingEvaluationFunction``).
"""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from .actuators import Actuator
from .environments import Environment
from .kernels3d import collide3d, move_multirotor, multirotor_apply, forage3d_update
from .robots import Robot
from .sensors import ConeTypeSensor, Sensor
from .world import World, FAR_AWAY


# ----------------------------------------------------------------------------- robot
@register("robot", "DroneRobot", "QuadcopterRobot")
class MultirotorRobot(Robot):
    """Flying robot with a spherical body. Needs a 3D environment."""

    motors = ("MultirotorActuator",)

    def __init__(self, world: World, args: Args):
        if world.dims != 3:
            raise ValueError("MultirotorRobot needs a 3D environment (e.g. AerialForageEnvironment)")
        if "radius" not in args and "diameter" not in args:
            args.set("radius", "0.1")
        super().__init__(world, args)
        self.z = args.float("z", 1.0)
        world.robot_z[:] = self.z

    def reset_positions(self) -> None:
        super().reset_positions()
        self.world.thrust[:] = 0

    def halt(self, mask) -> None:
        """A flying robot that breaks down sinks to the floor and stays just above it."""
        w = self.world
        gap = w.robot_z - w.robot_radius - 0.03
        w.thrust[mask] = 0
        w.thrust[..., 2] = np.where(mask, np.clip(-gap, -0.3, 0.3), w.thrust[..., 2])

    def move(self) -> None:
        w = self.world
        move_multirotor(w.robot_pos, w.robot_z, w.robot_ori, w.thrust, w.stop_timestep, w.robot_active, float(w.dt))


@register("actuator", "FlightActuator")
class MultirotorActuator(Actuator):
    """Forward speed in [-max_speed, max_speed] (m/s), yaw rate in [-max_turn, max_turn]
    (degrees/s) and climb rate in [-max_climb, max_climb] (m/s), with multiplicative noise."""

    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.max_speed = args.float("max_speed", getattr(robot, "max_speed", 0.2))
        self.max_turn = np.radians(args.float("max_turn", 90.0))
        self.max_climb = args.float("max_climb", getattr(robot, "max_climb", 0.1))
        self.noise = args.float("noise", 0.05)
        self.command = np.zeros((world.num_envs, world.num_robots, 3))
        self.scale = np.array([self.max_speed, self.max_turn, self.max_climb])

    def set_values(self, forward: np.ndarray, turn: np.ndarray, climb: np.ndarray) -> None:
        """NN values in [0, 1] -> commands (0.5 = still)."""
        self.command[..., 0] = (forward - 0.5) * 2.0 * self.scale[0]
        self.command[..., 1] = (turn - 0.5) * 2.0 * self.scale[1]
        self.command[..., 2] = (climb - 0.5) * 2.0 * self.scale[2]

    def switch_off(self, robots) -> None:
        self.command[robots] = 0

    def apply(self) -> None:
        w = self.world
        multirotor_apply(self.command, w.thrust, float(self.noise), w.robot_active, w.noise)


def _register_nn_output():
    from ..controllers.nn_io import NNOutput

    @register("nnoutput", "FlightNNOutput")
    class MultirotorNNOutput(NNOutput):
        n = 3

        def apply(self, v):
            self.actuator.set_values(v[..., 0], v[..., 1], v[..., 2])

    return MultirotorNNOutput


MultirotorNNOutput = _register_nn_output()


# ----------------------------------------------------------------------------- sensors
@register("sensor", "Obstacle3DSensor")
class ObstacleSensor(ConeTypeSensor):
    """Cones that measure the distance to the surface of spherical obstacles."""

    def targets(self):
        w = self.world
        return w.obstacles[..., :2], w.obstacle_active

    def targets_z(self):
        w = self.world
        return w.obstacles[..., 2], w.obstacles[..., 3]

    def update(self) -> None:
        self._max_light(*self.targets())


@register("sensor")
class AltitudeSensor(Sensor):
    """Two values: closeness to the floor and to the ceiling, (range - d) / range."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 1.0)
        self.n_values = 2
        self.nn_values = 2
        self.readings = np.zeros((world.num_envs, world.num_robots, 2))

    def update(self) -> None:
        w = self.world
        r = w.robot_radius
        floor = w.robot_z - r
        ceiling = (w.ceiling - w.robot_z - r) if w.ceiling > 0 else np.full_like(w.robot_z, np.inf)
        d = np.stack([floor, ceiling], -1)
        self.readings = np.where(d < self.range, (self.range - np.maximum(d, 0.0)) / self.range, 0.0)
        self.readings[~w.robot_active] = 0.0


# ----------------------------------------------------------------------------- collisions
def handle_collisions_3d(world: World, robot) -> None:
    w = world
    w.collided[:] = False
    collide3d(w.robot_pos, w.robot_z, w.robot_active, float(w.robot_radius), w.obstacles, w.obstacle_active,
              float(w.ceiling), float(w.boundary), w.collided, bool(robot.ignore_robot_collisions),
              w.noise)


# ----------------------------------------------------------------------------- environments
def _clear_of(points: np.ndarray, spheres: np.ndarray, gap) -> np.ndarray:
    """(M,): whether points (M, 3 or more) are further than ``gap`` from all their spheres (M, K, 4)."""
    d = np.linalg.norm(points[:, None, :3] - spheres[..., :3], axis=-1)
    return np.all(d > spheres[..., 3] + np.reshape(gap, (-1, 1)), axis=-1)


class Environment3D(Environment):
    """Base of the 3D environments: ceiling, cylindrical boundary and random spherical
    obstacles (``num_obstacles``, ``obstacle_radius``, ``obstacle_max_radius``)."""

    def __init__(self, world: World, args: Args):
        super().__init__(world, args)
        world.dims = 3
        world.ceiling = args.float("ceiling", 3.0)
        self.n_obstacles = args.int("num_obstacles", 0)
        self.obstacle_radius = args.float("obstacle_radius", 0.2)
        self.obstacle_max_radius = max(args.float("obstacle_max_radius", self.obstacle_radius), self.obstacle_radius)

    def place_obstacles(self, sample_xy, zmin: float, zmax: float, keep_out) -> None:
        """Rejection-sample obstacles. ``sample_xy(u)`` maps (M, 2) uniforms to (M, 2)
        positions; ``keep_out`` is a list of (x, y, z, radius) spheres to stay clear of."""
        w = self.world
        if self.n_obstacles <= 0:
            return
        tries = 30
        u = w.per_world_uniform((self.n_obstacles, tries, 4))  # same obstacles for the same seed
        rad = self.obstacle_radius + u[..., 3] * (self.obstacle_max_radius - self.obstacle_radius)
        z = zmin + rad + u[..., 2] * np.maximum(zmax - zmin - 2 * rad, 0.0)
        cand = np.concatenate([sample_xy(u[..., :2].reshape(-1, 2)).reshape(u.shape[:3] + (2,)),
                               z[..., None], rad[..., None]], -1)                       # (E, obstacles, tries, 4)
        # the spheres that each obstacle has to stay clear of: those of keep_out, then the ones before it
        first = len(keep_out)
        spheres = np.empty((w.num_envs, first + self.n_obstacles, 4))
        spheres[:, :first] = np.asarray(keep_out, dtype=float).reshape(-1, 4)
        for k in range(self.n_obstacles):
            spheres[:, first + k] = (FAR_AWAY, FAR_AWAY, 0.0, 0.0)                      # where no try fits
            todo = np.arange(w.num_envs)
            for t in range(tries):
                c = cand[todo, k, t]
                ok = _clear_of(c, spheres[todo, :first + k], c[:, 3])
                spheres[todo[ok], first + k] = c[ok]
                todo = todo[~ok]
                if not len(todo):
                    break
        w.add_obstacles(spheres[:, first:])

    def place_robots(self, center, spread: float, zmin: float, zmax: float) -> None:
        """Robots start at random positions within ``spread`` of ``center`` (x, y) and
        between zmin and zmax, with random headings (the same for the same seed)."""
        w = self.world
        u = w.per_world_uniform((w.num_robots, 4))
        r = np.sqrt(u[..., 0]) * spread
        a = u[..., 1] * 2 * np.pi
        w.robot_pos[..., 0] = center[0] + r * np.cos(a)
        w.robot_pos[..., 1] = center[1] + r * np.sin(a)
        w.robot_z[:] = zmin + u[..., 2] * (zmax - zmin)
        w.robot_ori[:] = u[..., 3] * 2 * np.pi - np.pi
        w.robot_pos[~w.robot_active] = FAR_AWAY


@register("environment", "Forage3DEnvironment")
class AerialForageEnvironment(Environment3D):
    """Prey float in a cylinder of radius ``forage_limit`` around a nest sphere of radius
    ``nest_limit`` at height ``nest_height``. Robots start in the nest; a prey released
    inside the nest counts as foraged (stats ``foraged``) and respawns elsewhere."""

    PREY_RADIUS = 0.04

    def __init__(self, world, args):
        super().__init__(world, args)
        self.nest_limit = args.float("nest_limit", 0.5)
        self.nest_height = args.float("nest_height", world.ceiling / 2)
        self.forage_limit = args.float("forage_limit", 2.5)
        self.forbidden_area = args.float("forbidden_area", self.forage_limit + 1.0)
        world.boundary = args.float("boundary", self.forage_limit + 0.5)
        self.n_prey = args.int("num_prey", 20)
        self.zmin = args.float("prey_min_height", 0.3)
        self.zmax = args.float("prey_max_height", world.ceiling - 0.3)
        self.start_spread = args.float("start_spread", self.nest_limit * 0.8)

    def _ring(self, u):
        inner, outer = self.nest_limit + 0.1, self.forage_limit
        r = np.sqrt(u[..., 0] * (outer ** 2 - inner ** 2) + inner ** 2)
        a = u[..., 1] * 2 * np.pi
        return np.stack([r * np.cos(a), r * np.sin(a)], -1)

    def setup(self) -> None:
        super().setup()
        w = self.world
        w.add_nests(np.zeros((1, 2)), self.nest_limit, z=self.nest_height)
        nest = (0.0, 0.0, self.nest_height, self.nest_limit + 0.3)
        self.place_obstacles(self._ring, 0.0, w.ceiling, [nest])
        w.allocate_prey(self.n_prey, self.PREY_RADIUS)
        u = w.per_world_uniform((self.n_prey, 40, 3))
        # each prey takes the first of its places that is clear of the obstacles, or else the last one
        e, p = (i.ravel() for i in np.indices((w.num_envs, self.n_prey)))
        for t in range(u.shape[2]):
            xy = self._ring(u[e, p, t, :2])
            z = self.zmin + u[e, p, t, 2] * (self.zmax - self.zmin)
            w.prey_pos[e, p], w.prey_z[e, p] = xy, z
            bad = ~_clear_of(np.column_stack([xy, z]), w.obstacles[e], 0.1)
            e, p = e[bad], p[bad]
            if not len(e):
                break
        w.prey_active[:] = True
        self.foraged = self.counter("foraged")
        self.place_robots((0.0, 0.0), self.start_spread, self.nest_height - self.nest_limit * 0.5,
                          self.nest_height + self.nest_limit * 0.5)

    def update(self) -> None:
        w = self.world
        if w.num_prey == 0:
            return
        forage3d_update(w.prey_pos, w.prey_z, w.prey_active, w.prey_carrier, 0.0, 0.0, float(self.nest_height),
                        float(self.nest_limit), float(self.nest_limit + 0.1), float(self.forage_limit),
                        float(self.zmin), float(self.zmax), w.obstacles, w.obstacle_active, 0.1, self.foraged,
                        w.noise)


@register("environment", "ObstacleField3DEnvironment")
class Navigation3DEnvironment(Environment3D):
    """Robots start at one end of a field of floating obstacles (x = -length/2) and must
    reach a target sphere (the nest, radius ``target_radius``) placed at a random height
    and lateral offset at the other end (x = +length/2)."""

    def __init__(self, world, args):
        super().__init__(world, args)
        self.length = args.float("length", 6.0)
        self.target_radius = args.float("target_radius", 0.4)
        self.lateral = args.float("lateral_range", 1.0)
        world.boundary = args.float("boundary", self.length / 2 + 1.0)
        if "num_obstacles" not in args:
            self.n_obstacles = 12
        if "obstacle_radius" not in args:
            self.obstacle_radius = 0.25
            self.obstacle_max_radius = max(self.obstacle_max_radius, 0.45)
        self.nest_limit = self.target_radius
        self.forage_limit = self.length / 2
        self.forbidden_area = world.boundary

    def setup(self) -> None:
        super().setup()
        w = self.world
        L = self.length
        u = w.per_world_uniform(2)
        tx = np.full(w.num_envs, L / 2 - 0.5)
        ty = (u[:, 0] * 2 - 1) * self.lateral
        tz = self.target_radius + 0.2 + u[:, 1] * (w.ceiling - 2 * self.target_radius - 0.4)
        w.add_nests(np.stack([tx, ty], -1)[:, None, :], self.target_radius, z=tz[:, None])
        self.target = np.stack([tx, ty, tz], -1)
        start = (-L / 2 + 0.5, 0.0)

        def field(uu):
            x = -L / 2 + 1.3 + uu[..., 0] * (L - 2.6)
            y = (uu[..., 1] * 2 - 1) * (self.lateral + 0.6)
            return np.stack([x, y], -1)

        self.place_obstacles(field, 0.0, w.ceiling, [(start[0], 0.0, w.ceiling / 2, 0.8)])
        self.place_robots(start, 0.4, 0.5, w.ceiling - 0.5)
        rel = np.stack([w.robot_pos[..., 0], w.robot_pos[..., 1], w.robot_z], -1) - self.target[:, None, :]
        self.start_distance = np.linalg.norm(rel, axis=-1)  # (E, N)
        self.reached = self.counter("reached")

    def distances(self) -> np.ndarray:
        w = self.world
        rel = np.stack([w.robot_pos[..., 0], w.robot_pos[..., 1], w.robot_z], -1) - self.target[:, None, :]
        return np.linalg.norm(rel, axis=-1)

    def update(self) -> None:
        w = self.world
        inside = (self.distances() < self.target_radius) & w.robot_active
        self.reached += inside.sum(-1)


def _register_evaluation():
    from ..evolution.evaluation import _PerRobotEvaluationFunction

    @register("evaluation")
    class Navigation3DEvaluationFunction(_PerRobotEvaluationFunction):
        """Per step and robot: closeness to the target (1 - d / start distance), +1 while
        inside the target and -``collision_penalty`` while touching an obstacle, the floor,
        the ceiling or another robot. Averaged over robots and steps (best is about 2)."""

        def __init__(self, simulator, args):
            super().__init__(simulator, args)
            self.penalty = args.float("collision_penalty", 1.0)

        def update(self, simulator):
            w = simulator.world
            env = simulator.environment
            d = env.distances()
            close = 1.0 - np.clip(d / np.maximum(env.start_distance, 1e-9), 0.0, 1.0)
            inside = d < env.target_radius
            f = close + inside - self.penalty * w.collided
            self.robot_total += np.where(w.robot_active, f, 0.0) / w.steps

    return Navigation3DEvaluationFunction


Navigation3DEvaluationFunction = _register_evaluation()
