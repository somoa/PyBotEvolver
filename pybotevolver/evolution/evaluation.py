"""Fitness (evaluation) functions, computed for all worlds at once (arrays of shape (E,))."""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register, lookup
from ..sim.geometry import norm


class EvaluationFunction:
    def __init__(self, simulator, args: Args):
        self.simulator = simulator
        self.args = args
        self.fitness = np.zeros(simulator.world.E)

    def update(self, simulator) -> None:
        pass

    def get_fitness(self) -> np.ndarray:
        """Fitness of every world, shape (worlds,)."""
        return self.fitness

    def get_robot_fitness(self):
        """Optional fitness of every robot, shape (worlds, robots), or None.

        Functions that can score robots one by one return it here. Reinforcement learning
        uses it to give each robot its own reward (``rewardsharing=robot``); evolution only
        uses :meth:`get_fitness`.
        """
        return None


@register("evaluation")
class EmptyEvaluationFunction(EvaluationFunction):
    pass


@register("evaluation")
class ForagingEvaluationFunction(EvaluationFunction):
    """Fitness = number of prey delivered to the nest."""

    def get_fitness(self):
        return self.fitness + self.simulator.world.stats.get("foraged", 0.0)


@register("evaluation")
class SimpleForagingEvaluationFunction(EvaluationFunction):
    """Prey delivered plus small shaping terms (carrying prey, staying in the arena,
    moving prey towards the nest)."""

    def get_fitness(self):
        return self.fitness + self.simulator.world.stats.get("foraged", 0.0)

    def update(self, simulator):
        w = simulator.world
        env = simulator.environment
        d = norm(w.robot_pos, w.java_math)
        active = w.robot_active
        beyond_forbidden = ((d > env.forbidden_area) & active).sum(-1)
        beyond_forage = ((d > env.forage_limit) & (d <= env.forbidden_area) & active).sum(-1)
        with_prey = ((w.carrying >= 0) & active).sum(-1)
        reward = np.zeros(w.E)
        if w.P > 0:
            lp = norm(w.prey_pos, w.java_math)
            counted = (lp > 0.2) & w.prey_active
            inv = np.where(counted, 1.0 / np.where(counted, lp, 1.0), 0.0).sum(-1)
            n = counted.sum(-1)
            reward = np.where(n > 0, inv / np.maximum(n, 1), 0.0)
        self.fitness += with_prey * 0.0001 + beyond_forbidden * -0.1 + beyond_forage * -0.0001 + reward * 0.001


@register("evaluation")
class StayAtDistanceToNestEvaluationFunction(EvaluationFunction):
    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.distance = args.float("distance", 1.0)

    def update(self, simulator):
        w = simulator.world
        d = norm(w.robot_pos, w.java_math)
        f = 1.0 / (np.abs(self.distance - d) + 0.1) * 0.1
        self.fitness += np.where(w.robot_active, f, 0.0).sum(-1)


@register("evaluation")
class PreyAggregationEvaluationFunction(EvaluationFunction):
    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.robot_percentage = args.float("robotpercentage", 1.0)
        self.prey_percentage = args.float("preypercentage", 1.0)
        self.prey_distance = args.float("preydistance", 1.0)
        self.robot_distance = args.float("robotdistance", 1.0)

    def update(self, simulator):
        w = simulator.world
        ok = w.robot_active & ~w.collided  # robots in a collision do not count
        rr = norm(w.robot_pos[:, :, None] - w.robot_pos[:, None, :], w.java_math)
        pair = np.triu(np.ones((w.N, w.N), dtype=bool), 1)[None] & ok[:, :, None] & w.robot_active[:, None, :]
        f = np.where(pair & (rr < self.robot_distance), (self.robot_distance - rr) * self.robot_percentage, 0.0)
        total = f.sum((1, 2))
        if w.P > 0:
            rp = norm(w.robot_pos[:, :, None] - w.prey_pos[:, None, :], w.java_math)
            m = ok[:, :, None] & w.prey_active[:, None, :] & (rp < self.prey_distance)
            total += np.where(m, (self.prey_distance - rp) * self.prey_percentage, 0.0).sum((1, 2))
        self.fitness += total / w.steps


@register("evaluation")
class TwoNestForagingEvaluationFunction(EvaluationFunction):
    """Prey delivered to either nest of a TwoNestForageEnvironment (``nest=a|b|both``)."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.nest = (args.str("nest", "both") or "both").lower()

    def get_fitness(self):
        s = self.simulator.world.stats
        a, b = s.get("foraged_a", 0.0), s.get("foraged_b", 0.0)
        return self.fitness + {"a": a, "b": b}.get(self.nest, a + b)


@register("evaluation")
class PhototaxisEvaluationFunction(EvaluationFunction):
    """For a PhototaxisEnvironment: every step each robot scores how much of its starting
    distance to the light it has covered (0 where it started, 1 on the light), minus
    ``wallpenalty`` (0.5) while it touches a wall or another robot. Scores are divided by the
    number of steps, so a robot that gets there sooner scores more. The world fitness is the
    average over the active robots."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.wall_penalty = args.float("wallpenalty", 0.5)
        self.robot_fitness = np.zeros((simulator.world.E, simulator.world.N))

    def _score(self, w, env) -> np.ndarray:
        d = norm(w.robot_pos - w.light_pos[:, :1, :], w.java_math)
        return np.clip(1 - d / env.start_distance, 0, 1)

    def update(self, simulator):
        w = simulator.world
        s = self._score(w, simulator.environment) - self.wall_penalty * w.collided
        self.robot_fitness += np.where(w.robot_active, s, 0.0) / w.steps

    def get_robot_fitness(self):
        return self.robot_fitness

    def get_fitness(self):
        active = self.simulator.world.robot_active
        return self.fitness + self.robot_fitness.sum(-1) / np.maximum(active.sum(-1), 1)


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


def create_evaluation(simulator, args: Args) -> EvaluationFunction:
    return lookup("evaluation", args.classname() or "EmptyEvaluationFunction")(simulator, args)
