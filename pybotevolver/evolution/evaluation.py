"""Fitness (evaluation) functions, computed for all worlds at once (arrays of shape (E,))."""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import lookup, no_old_methods, register
from ..sim.geometry import norm, pairwise_distances


class EvaluationFunction:
    """Scores every world. Subclasses add to :attr:`total` (worlds,) in :meth:`update`, which runs after every
    step, or override :meth:`fitness`, which is read at the end."""

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        no_old_methods(cls, get_fitness="fitness", get_robot_fitness="robot_fitness")

    def __init__(self, simulator, args: Args):
        self.simulator = simulator
        self.args = args
        self.total = np.zeros(simulator.world.num_envs)

    def update(self, simulator) -> None:
        pass

    def reset(self, simulator) -> None:
        """Start again from zero, for a simulator that has been reset."""
        self.__init__(simulator, self.args)

    def fitness(self) -> np.ndarray:
        """Fitness of every world, shape (num_envs,)."""
        return self.total

    def robot_fitness(self):
        """Optional fitness of every robot, shape (worlds, robots), or None.

        Functions that can score robots one by one return it here. Reinforcement learning
        uses it to give each robot its own reward (``rewardsharing=robot``); evolution only
        uses :meth:`fitness`.
        """
        return None


@register("evaluation")
class EmptyEvaluationFunction(EvaluationFunction):
    pass


@register("evaluation")
class ForagingEvaluationFunction(EvaluationFunction):
    """Fitness = number of prey delivered to the nest."""

    def fitness(self):
        return self.total + self.simulator.world.stats.get("foraged", 0.0)


@register("evaluation")
class SimpleForagingEvaluationFunction(EvaluationFunction):
    """Prey delivered plus small shaping terms (carrying prey, staying in the arena,
    moving prey towards the nest)."""

    def fitness(self):
        return self.total + self.simulator.world.stats.get("foraged", 0.0)

    def update(self, simulator):
        w = simulator.world
        env = simulator.environment
        d = norm(w.robot_pos, w.java_math)
        active = w.robot_active
        beyond_forbidden = ((d > env.forbidden_area) & active).sum(-1)
        beyond_forage = ((d > env.forage_limit) & (d <= env.forbidden_area) & active).sum(-1)
        with_prey = ((w.carrying >= 0) & active).sum(-1)
        reward = np.zeros(w.num_envs)
        if w.num_prey > 0:
            lp = norm(w.prey_pos, w.java_math)
            counted = (lp > 0.2) & w.prey_active
            inv = np.where(counted, 1.0 / np.where(counted, lp, 1.0), 0.0).sum(-1)
            n = counted.sum(-1)
            reward = np.where(n > 0, inv / np.maximum(n, 1), 0.0)
        self.total += with_prey * 0.0001 + beyond_forbidden * -0.1 + beyond_forage * -0.0001 + reward * 0.001


@register("evaluation")
class StayAtDistanceToNestEvaluationFunction(EvaluationFunction):
    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.distance = args.float("distance", 1.0)

    def update(self, simulator):
        w = simulator.world
        d = norm(w.robot_pos, w.java_math)
        f = 1.0 / (np.abs(self.distance - d) + 0.1) * 0.1
        self.total += np.where(w.robot_active, f, 0.0).sum(-1)


@register("evaluation")
class PreyAggregationEvaluationFunction(EvaluationFunction):
    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.robot_percentage = args.float("robot_percentage", 1.0)
        self.prey_percentage = args.float("prey_percentage", 1.0)
        self.prey_distance = args.float("prey_distance", 1.0)
        self.robot_distance = args.float("robot_distance", 1.0)

    def update(self, simulator):
        w = simulator.world
        ok = w.robot_active & ~w.collided  # robots in a collision do not count
        rr = pairwise_distances(w.robot_pos, w.robot_pos, w.java_math)
        pair = np.triu(np.ones((w.num_robots, w.num_robots), dtype=bool), 1)[None] & ok[:, :, None] & w.robot_active[:, None, :]
        f = np.where(pair & (rr < self.robot_distance), (self.robot_distance - rr) * self.robot_percentage, 0.0)
        total = f.sum((1, 2))
        if w.num_prey > 0:
            rp = pairwise_distances(w.robot_pos, w.prey_pos, w.java_math)
            m = ok[:, :, None] & w.prey_active[:, None, :] & (rp < self.prey_distance)
            total += np.where(m, (self.prey_distance - rp) * self.prey_percentage, 0.0).sum((1, 2))
        self.total += total / w.steps


@register("evaluation")
class TwoNestForagingEvaluationFunction(EvaluationFunction):
    """Prey delivered to either nest of a TwoNestForageEnvironment (``nest=a|b|both``)."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.nest = (args.str("nest", "both") or "both").lower()

    def fitness(self):
        s = self.simulator.world.stats
        a, b = s.get("foraged_a", 0.0), s.get("foraged_b", 0.0)
        return self.total + {"a": a, "b": b}.get(self.nest, a + b)


@register("evaluation")
class PhototaxisEvaluationFunction(EvaluationFunction):
    """For a PhototaxisEnvironment: every step each robot scores how much of its starting
    distance to the light it has covered (0 where it started, 1 on the light), minus
    ``wall_penalty`` (0.5) while it touches a wall or another robot. Scores are divided by the
    number of steps, so a robot that gets there sooner scores more. The world fitness is the
    average over the active robots."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.wall_penalty = args.float("wall_penalty", 0.5)
        self.robot_total = np.zeros((simulator.world.num_envs, simulator.world.num_robots))

    def _score(self, w, env) -> np.ndarray:
        d = norm(w.robot_pos - w.light_pos[:, :1, :], w.java_math)
        return np.clip(1 - d / env.start_distance, 0, 1)

    def update(self, simulator):
        w = simulator.world
        s = self._score(w, simulator.environment) - self.wall_penalty * w.collided
        self.robot_total += np.where(w.robot_active, s, 0.0) / w.steps

    def robot_fitness(self):
        return self.robot_total

    def fitness(self):
        active = self.simulator.world.robot_active
        return self.total + self.robot_total.sum(-1) / np.maximum(active.sum(-1), 1)


@register("evaluation")
class PhotophobiaEvaluationFunction(PhototaxisEvaluationFunction):
    """The opposite of phototaxis: every step each robot scores its distance to the light
    divided by ``distance`` (default: the arena diagonal), up to 1, minus the same wall
    penalty."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        self.distance = args.float("distance", float(np.hypot(w.width, w.height)))

    def _score(self, w, env):
        d = norm(w.robot_pos - w.light_pos[:, :1, :], w.java_math)
        return np.clip(d / self.distance, 0, 1)


class _PerRobotEvaluationFunction(EvaluationFunction):
    """Base of functions that score every robot; the world fitness is the average robot."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.robot_total = np.zeros((simulator.world.num_envs, simulator.world.num_robots))

    def robot_fitness(self):
        return self.robot_total

    def fitness(self):
        active = self.simulator.world.robot_active
        return self.total + self.robot_total.sum(-1) / np.maximum(active.sum(-1), 1)


@register("evaluation")
class AggregationEvaluationFunction(_PerRobotEvaluationFunction):
    """How close together the robots are. Every step a robot scores its closeness to each other
    robot, averaged: 1 when touching it, falling to 0 at ``distance`` (2.0) metres. Scores are
    divided by the number of steps, so the fitness is between 0 and 1."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.distance = args.float("distance", 2.0)

    def update(self, simulator):
        w = simulator.world
        touching = 2 * w.robot_radius
        d = pairwise_distances(w.robot_pos, w.robot_pos, w.java_math)
        other = w.robot_active[:, None, :] & w.robot_active[:, :, None] & ~np.eye(w.num_robots, dtype=bool)[None]
        close = np.clip(1 - (d - touching) / (self.distance - touching), 0, 1)
        self.robot_total += np.where(other, close, 0.0).sum(-1) / np.maximum(other.sum(-1), 1) / w.steps


@register("evaluation")
class CoverageEvaluationFunction(_PerRobotEvaluationFunction):
    """How much of the arena the swarm watches over. A robot covers the floor within ``radius``
    (0.6) metres. Every step the swarm scores the covered floor divided by the most it could
    cover (the whole arena, or the area of all its discs if that is smaller), averaged over the
    steps. A spot near several robots counts only for the closest one."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        self.radius = args.float("radius", 0.6)
        cell = args.float("cell", 0.2)
        nx, ny = max(1, int(round(w.width / cell))), max(1, int(round(w.height / cell)))
        x = ((np.arange(nx) + 0.5) / nx - 0.5) * w.width
        y = ((np.arange(ny) + 0.5) / ny - 0.5) * w.height
        self.cells = np.stack(np.meshgrid(x, y, indexing="ij"), -1).reshape(-1, 2)
        per_robot = np.pi * self.radius ** 2 / (w.width / nx * w.height / ny)
        n = np.maximum(w.robot_active.sum(-1), 1)
        self.share = np.minimum(per_robot, len(self.cells) / n)[:, None]  # cells of a perfect robot

    def update(self, simulator):
        from ..sim.kernels import nearest_cells
        w = simulator.world
        self.robot_total += nearest_cells(self.cells, w.robot_pos, w.robot_active, self.radius) / self.share / w.steps


@register("evaluation")
class ExplorationEvaluationFunction(_PerRobotEvaluationFunction):
    """How much of the arena the robots visit. The floor is divided into squares with a side of
    ``cell`` (0.2) metres, and the fitness is the share of them that the centre of some robot has been
    in, minus ``wall_penalty`` (0.5) times the share of the time a robot touches a wall or another
    robot. Each robot scores the squares it was the first to visit."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        cell = args.float("cell", 0.2)
        self.shape = max(1, int(round(w.width / cell))), max(1, int(round(w.height / cell)))
        self.wall_penalty = args.float("wall_penalty", 0.5)
        self.visited = np.zeros((w.num_envs, self.shape[0] * self.shape[1]), dtype=bool)

    def update(self, simulator):
        w = simulator.world
        nx, ny = self.shape
        i = np.clip(((w.robot_pos[..., 0] / w.width + 0.5) * nx).astype(int), 0, nx - 1)
        j = np.clip(((w.robot_pos[..., 1] / w.height + 0.5) * ny).astype(int), 0, ny - 1)
        cells, worlds = i * ny + j, np.arange(w.num_envs)
        share = w.robot_active.sum(-1) / self.visited.shape[1]  # the fitness is the average robot
        for n in range(w.num_robots):
            new = w.robot_active[:, n] & ~self.visited[worlds, cells[:, n]]
            self.visited[worlds[new], cells[new, n]] = True
            self.robot_total[:, n] += new * share
        self.robot_total -= self.wall_penalty * (w.collided & w.robot_active) / w.steps


@register("evaluation")
class GuidedForagingEvaluationFunction(EvaluationFunction):
    """Prey delivered, plus hints that make foraging learnable step by step. Each robot scores
    ``delivery`` (1) per prey it drops in the nest, and while it carries a prey it holds
    ``pickup`` (0.2) plus up to ``carry`` (0.5) as it gets closer to the nest; it loses both if
    it drops the prey elsewhere, so only deliveries pay in the long run. Meant as a
    reinforcement learning reward: it scores every robot separately."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        self.delivery = args.float("delivery", 1.0)
        self.pickup = args.float("pickup", 0.2)
        self.carry = args.float("carry", 0.5)
        self.delivered = np.zeros((w.num_envs, w.num_robots))
        self.holding = np.zeros((w.num_envs, w.num_robots))
        self.was_carrying = np.zeros((w.num_envs, w.num_robots), dtype=bool)
        self.foraged = np.zeros(w.num_envs)

    def update(self, simulator):
        w, env = simulator.world, simulator.environment
        d = norm(w.robot_pos, w.java_math)
        if w.dims == 3:
            d = np.hypot(d, w.robot_z - env.nest_height)
        carrying = w.carrying >= 0
        total = np.array(w.stats.get("foraged", np.zeros(w.num_envs)), dtype=float)
        # share the prey that reached the nest in this step among the robots that dropped one there
        dropped = self.was_carrying & ~carrying & (d < env.nest_limit + 2 * w.robot_radius)
        self.delivered += np.where(dropped, ((total - self.foraged) / np.maximum(dropped.sum(-1), 1))[:, None], 0.0)
        self.foraged = total
        self.was_carrying = carrying
        self.holding = np.where(carrying, self.pickup + self.carry * np.clip(1 - d / env.forage_limit, 0, 1), 0.0)

    def robot_fitness(self):
        return self.delivery * self.delivered + self.holding

    def fitness(self):
        return self.total + self.robot_fitness().sum(-1)


def create_evaluation(simulator, args: Args) -> EvaluationFunction:
    return lookup("evaluation", args.classname() or "EmptyEvaluationFunction")(simulator, args)
