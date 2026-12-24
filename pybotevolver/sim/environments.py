"""Environments (tasks' worlds). Ports of ``simulation.environment.*``."""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from .geometry import norm
from .kernels import round_forage_update
from .world import World


def random_in_disc(u: np.ndarray, radius: float) -> np.ndarray:
    """Points spread evenly over a disc, from uniform numbers u[..., 0] and u[..., 1]."""
    r, a = np.sqrt(u[..., 0]) * radius, u[..., 1] * 2 * np.pi
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


class Environment:
    def __init__(self, world: World, args: Args):
        self.world = world
        self.args = args
        world.width = args.float("width", 4.0)
        world.height = args.float("height", 4.0)
        world.steps = args.int("steps", 100)
        self.steps = world.steps
        self.forage_limit = 0.0
        self.forbidden_area = 0.0
        self.nest_limit = 0.0
        self.robot = None
        # optional extra walls: walls=(cx,cy,w,h;cx,cy,w,h) and/or arena=1 (box of width x height)
        self._extra_walls = []
        spec = args.str("walls")
        if spec:
            for chunk in spec.replace(";", "|").split("|"):
                vals = [float(x) for x in chunk.split(",") if x]
                if len(vals) == 4:
                    self._extra_walls.append(vals)
        if args.bool("arena"):
            W, H, t = world.width, world.height, args.float("wallthickness", 0.05)
            self._extra_walls += [[0, H / 2 + t / 2, W + 2 * t, t], [0, -H / 2 - t / 2, W + 2 * t, t],
                                  [W / 2 + t / 2, 0, t, H], [-W / 2 - t / 2, 0, t, H]]

    def setup(self) -> None:
        if self._extra_walls:
            self.world.add_walls(np.asarray(self._extra_walls))

    def update(self) -> None:
        pass

    # helpers ---------------------------------------------------------------------------
    def counter(self, name: str) -> np.ndarray:
        w = self.world
        if name not in w.stats:
            w.stats[name] = np.zeros(w.E)
        return w.stats[name]

    def place_robots(self, pos: np.ndarray, orientation: np.ndarray) -> None:
        """Move the robots that exist to ``pos`` (E, N, 2) with headings (E, N), in radians."""
        w = self.world
        w.robot_pos[:] = np.where(w.robot_active[..., None], pos, w.robot_pos)
        w.robot_ori[:] = np.where(w.robot_active, orientation, w.robot_ori)

    def drop_prey_of_colliding_robots(self, new_positions) -> None:
        """Robots involved in a collision lose their prey, which is relocated."""
        w = self.world
        mask = (w.carrying >= 0) & w.collided & w.robot_active
        if not np.any(mask):
            return
        e, n = np.nonzero(mask)
        p = w.carrying[e, n]
        w.prey_carrier[e, p] = -1
        w.carrying[e, n] = -1
        w.prey_pos[e, p] = new_positions(e)


@register("environment")
class EmptyEnvironment(Environment):
    pass


@register("environment")
class ScatteredEnvironment(Environment):
    """An empty arena where every robot starts at a random place with a random heading.

    Parameters: ``margin`` (0.3, keeps the robots away from the edges), ``startradius`` (0; above
    0 the robots start bunched up, within this distance of the centre), plus the usual
    ``width``, ``height``, ``steps`` and ``arena``. Use it for tasks about the swarm itself,
    such as aggregation and coverage.
    """

    def __init__(self, world, args):
        super().__init__(world, args)
        self.margin = args.float("margin", 0.3)
        self.start_radius = args.float("startradius", 0.0)

    def setup(self) -> None:
        super().setup()
        w = self.world
        u = w.per_world_uniform((w.N, 3))
        if self.start_radius > 0:
            pos = random_in_disc(u, self.start_radius)
        else:
            pos = (u[..., :2] * 2 - 1) * (np.array([w.width / 2, w.height / 2]) - self.margin)
        self.place_robots(pos, u[..., 2] * 2 * np.pi)


@register("environment")
class RoundForageEnvironment(Environment):
    PREY_RADIUS = 0.025
    PREY_MASS = 1.0

    def __init__(self, world, args):
        super().__init__(world, args)
        self.nest_limit = args.float("nestlimit", 0.5)
        self.forage_limit = args.float("foragelimit", 2.0)
        self.forbidden_area = args.float("forbiddenarea", 5.0)
        density = args.float("densityofpreys")
        if density is not None:
            self.n_prey = int(density * np.pi * self.forage_limit ** 2 + 0.5)
        else:
            self.n_prey = args.int("numberofpreys", 20)
        # radius of the disc around the nest centre where robots start (0: all at their x, y)
        self.start_spread = args.float("startspread", 0.0)

    def _random_positions(self, u: np.ndarray) -> np.ndarray:
        radius = u[..., 0] * (self.forage_limit - self.nest_limit) + self.nest_limit
        angle = u[..., 1] * 2 * np.pi
        return np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)

    def setup(self) -> None:
        super().setup()
        w = self.world
        w.allocate_prey(self.n_prey, self.PREY_RADIUS, self.PREY_MASS)
        w.prey_pos[:] = self._random_positions(w.per_world_uniform((self.n_prey, 2)))
        w.prey_active[:] = True
        w.add_nests(np.zeros((1, 2)), self.nest_limit)
        self.foraged = self.counter("foraged")
        if self.start_spread > 0:
            u = w.per_world_uniform((w.N, 3))
            self.place_robots(random_in_disc(u, self.start_spread), u[..., 2] * 2 * np.pi)

    def update(self) -> None:
        w = self.world
        if w.P == 0:
            return
        round_forage_update(w.prey_pos, w.prey_active, w.prey_carrier, 0.0, 0.0, float(self.nest_limit),
                            float(self.nest_limit), float(self.forage_limit), self.foraged, w.java_math)


@register("environment")
class TwoNestForageEnvironment(Environment):
    PREY_RADIUS = 0.025
    PREY_MASS = 1.0

    def __init__(self, world, args):
        super().__init__(world, args)
        self.nest_distance = args.float("nestdistance", 2.0)
        self.nest_limit = args.float("nestlimit", 0.5)
        self.forage_limit = args.float("foragelimit", 2.0)
        self.forbidden_area = args.float("forbiddenarea", 5.0)
        density = args.float("densityoffood")
        if density is not None:
            self.n_prey = int(density * np.pi * self.forage_limit ** 2 + 0.5)
        else:
            self.n_prey = args.int("amountfood", 20)

    def _random_positions(self, n_worlds_or_e, draw) -> np.ndarray:
        """Rejection-sample positions inside the forage radius but outside both nests."""
        pos = None
        out = None
        todo = None
        while True:
            u = draw(todo)
            radius = u[..., 0] * self.forage_limit
            angle = u[..., 1] * 2 * np.pi
            p = np.stack([radius * np.cos(angle), radius * np.sin(angle)], -1)
            if out is None:
                out = p
                bad = self._in_nest(out)
            else:
                out[todo] = p
                bad = self._in_nest(out)
            if not np.any(bad):
                return out
            todo = bad

    def _in_nest(self, p: np.ndarray) -> np.ndarray:
        a = np.array([-self.nest_distance / 2, 0.0])
        b = np.array([self.nest_distance / 2, 0.0])
        return (np.linalg.norm(p - a, axis=-1) < self.nest_limit) | (np.linalg.norm(p - b, axis=-1) < self.nest_limit)

    def setup(self) -> None:
        super().setup()
        w = self.world
        w.add_nests(np.array([[-self.nest_distance / 2, 0.0], [self.nest_distance / 2, 0.0]]),
                    self.nest_limit, team=[1, 2])
        w.allocate_prey(self.n_prey, self.PREY_RADIUS, self.PREY_MASS)
        base = w.per_world_uniform((self.n_prey, 2))
        rngs = w.setup_rngs()

        def draw(todo):
            if todo is None:
                return base
            out = np.empty((int(todo.sum()), 2))
            idx = np.argwhere(todo)
            for k, (e, p) in enumerate(idx):
                out[k] = rngs[e].random(2)
            return out

        w.prey_pos[:] = self._random_positions(w.E, draw)
        w.prey_active[:] = True
        self.foraged_a = self.counter("foraged_a")
        self.foraged_b = self.counter("foraged_b")

    def _respawn(self, e: np.ndarray) -> np.ndarray:
        return self._random_positions(len(e), lambda todo: self.world.rng.random(
            (len(e), 2) if todo is None else (int(todo.sum()), 2)))

    def update(self) -> None:
        w = self.world
        self.drop_prey_of_colliding_robots(self._respawn)
        for k, counter in ((0, self.foraged_a), (1, self.foraged_b)):
            d = norm(w.prey_pos - w.nest_pos[:, k:k + 1, :], w.java_math)
            hit = w.prey_enabled & (d < self.nest_limit)
            if np.any(hit):
                w.prey_active[hit] = False
                counter += hit.sum(-1)


@register("environment")
class GroupedPreyEnvironment(Environment):
    PREY_RADIUS = 0.05
    PREY_MASS = 1.0

    def __init__(self, world, args):
        super().__init__(world, args)
        self.nest_limit = args.float("nestlimit", 0.5)
        self.forbidden_area = args.float("forbiddenarea", 5.0)
        world.width = world.height = self.forbidden_area * 2
        self.forage_limit = args.float("foragelimit", 4.0)
        self.prey_angle_arg = args.float("preyangle")
        self.prey_min = args.float("preymindistance", 3.0)
        self.prey_max = args.float("preymaxdistance", 5.0)
        self.n_prey = args.int("amountoffood", 10)
        self.increase_distance = args.bool("preyincreasedistance")
        self.total_samples = args.int("totalsamples", 5)
        self.redeploy = args.bool("redeployprey")
        self.redeploy_counter = args.int("redeploycounter", 0)

    def _new_center(self, u_angle, u_dist, sample) -> tuple:
        angle = u_angle * 2 * np.pi if self.prey_angle_arg is None else np.full_like(u_angle, self.prey_angle_arg)
        gap = self.prey_max - self.prey_min
        center = self.prey_min + u_dist * gap
        if self.increase_distance:
            center = self.prey_min + (gap / max(self.total_samples - 1, 1)) * sample
        return angle, center

    def setup(self) -> None:
        super().setup()
        w = self.world
        u = w.per_world_uniform(2)
        self.angle, self.center = self._new_center(u[:, 0], u[:, 1], w.sample_index.astype(float))
        w.allocate_prey(self.n_prey, self.PREY_RADIUS, self.PREY_MASS)
        w.prey_pos[:] = self._prey_position(np.arange(w.E))[:, None, :]
        w.prey_active[:] = True
        w.add_nests(np.zeros((1, 2)), self.nest_limit)
        self.foraged = self.counter("foraged")
        self.redeploy_left = np.full(w.E, self.redeploy_counter)

    def _prey_position(self, e: np.ndarray) -> np.ndarray:
        return np.stack([self.center[e] * np.cos(self.angle[e]), self.center[e] * np.sin(self.angle[e])], -1)

    def update(self) -> None:
        w = self.world
        if self.redeploy:
            empty = ~w.prey_active.any(-1)
            if np.any(empty):
                u = w.rng.random((w.E, 2))
                a, c = self._new_center(u[:, 0], u[:, 1], w.sample_index.astype(float))
                self.angle = np.where(empty, a, self.angle)
                self.center = np.where(empty, c, self.center)
                self.redeploy_left = np.where(empty, self.redeploy_counter, self.redeploy_left)
                w.prey_active[empty] = True
                w.prey_carrier[empty] = -1
                w.carrying[empty] = -1
                w.prey_pos[empty] = self._prey_position(np.nonzero(empty)[0])[:, None, :]
        dist = norm(w.prey_pos, w.java_math)
        hit = w.prey_enabled & (dist < self.nest_limit)
        if np.any(hit):
            e, p = np.nonzero(hit)
            for ei, pi in zip(e.tolist(), p.tolist()):  # sparse event, sequential semantics
                if self.redeploy and self.redeploy_left[ei] <= 0:
                    w.prey_active[ei, pi] = False
                else:
                    w.prey_pos[ei, pi] = self._prey_position(np.array([ei]))[0]
                    if self.redeploy:
                        self.redeploy_left[ei] -= 1
            np.add.at(self.foraged, e, 1)
        self.drop_prey_of_colliding_robots(self._prey_position)


@register("environment")
class DoubleLightPoleEnvironment(Environment):
    def __init__(self, world, args):
        super().__init__(world, args)
        self.width_pole = args.float("widthpole", -1.0)
        self.height_pole = args.float("heightpole", 0.0)
        self.light_pole_distance = args.float("lightpoledistance", 2.0)
        self.light_pole_radius = args.float("lightpoleradius", 0.10)

    def setup(self) -> None:
        super().setup()
        x2 = self.width_pole + self.light_pole_distance
        self.world.add_lights(np.array([[self.width_pole, self.height_pole], [x2, self.height_pole]]),
                              self.light_pole_radius)


@register("environment")
class PhototaxisEnvironment(Environment):
    """A walled arena with one light. Each sample puts the light at a random place and every
    robot at a random place at least ``mindistance`` from it, with a random heading.

    Parameters: ``lightradius`` (0.1), ``mindistance`` (1.5), ``margin`` (0.3, keeps the light
    and the robots away from the walls), plus the usual ``width``, ``height``, ``steps`` and
    ``arena``. The distance of every robot to the light at the start is kept in
    ``start_distance`` (shape (worlds, robots)) for the evaluation functions.

    ``lightposition=(x,y)`` and ``startposition=(x,y)`` fix those places instead, for arenas with
    ``walls`` where random places could end up inside one. Around a fixed start, robots are placed
    at random within ``startspread`` (0) metres. ``startorientation`` fixes the heading, in degrees.
    """

    TRIES = 20

    def __init__(self, world, args):
        super().__init__(world, args)
        self.light_radius = args.float("lightradius", 0.1)
        self.min_distance = args.float("mindistance", 1.5)
        self.margin = args.float("margin", 0.3)
        self.light_position = self._point("lightposition")
        self.start_position = self._point("startposition")
        self.start_spread = args.float("startspread", 0.0)
        self.start_orientation = args.float("startorientation")
        self.start_distance = np.ones((world.E, 0))

    def _point(self, key):
        v = self.args.floats(key)
        if v is not None and len(v) != 2:
            raise ValueError(f"{key} needs two numbers, such as {key}=(1,0.5)")
        return v

    def setup(self) -> None:
        super().setup()
        w = self.world
        half = np.array([w.width / 2, w.height / 2]) - self.margin
        # random numbers come from each world's seed: equal seeds give equal layouts
        u = w.per_world_uniform((2 + self.TRIES * w.N * 3,))
        light = (u[:, 0:2] * 2 - 1) * half                                   # (E, 2)
        if self.light_position:
            light = np.tile(self.light_position, (w.E, 1)).astype(float)
        cand = u[:, 2:].reshape(w.E, self.TRIES, w.N, 3)
        pos = (cand[..., 0:2] * 2 - 1) * half                                # (E, T, N, 2)
        if self.start_position:
            pos = self.start_position + random_in_disc(cand, self.start_spread)
        far = np.linalg.norm(pos - light[:, None, None, :], axis=-1) >= self.min_distance
        pick = np.argmax(far, axis=1)                                        # first layout far enough
        e, n = np.meshgrid(np.arange(w.E), np.arange(w.N), indexing="ij")
        w.add_lights(light[:, None, :], self.light_radius)
        active = w.robot_active
        w.robot_pos[:] = np.where(active[..., None], pos[e, pick, n], w.robot_pos)
        heading = cand[e, pick, n, 2] * 2 * np.pi
        if self.start_orientation is not None:
            heading = np.full_like(heading, np.radians(self.start_orientation))
        w.robot_ori[:] = np.where(active, heading, w.robot_ori)
        self.start_distance = np.maximum(np.linalg.norm(w.robot_pos - light[:, None, :], axis=-1), 1e-6)
