"""Fitness functions of the swarm tasks: flocking, dispersion, collective transport and
predator-prey. The worlds and sensors are in ``sim/swarm.py``."""
from __future__ import annotations

import numpy as np

from ..registry import register
from ..sim.swarm import pairwise
from .evaluation import EvaluationFunction, _PerRobotEvaluationFunction


@register("evaluation")
class FlockingEvaluationFunction(_PerRobotEvaluationFunction):
    """Travelling together. A robot's velocity is how far it got in the last ``window`` (5)
    seconds, as a share of the farthest it could get, so turning on the spot or in small circles
    counts for little. Every step each robot scores, for every other robot within ``distance``
    (1.0), how well their velocities agree (the dot product, 1 when both go straight the same
    way at top speed), averaged over all the other robots, minus ``collision_penalty`` (0.2)
    while touching something. The fitness is the average over robots and steps, at most 1.
    ``max_speed`` is the robots' top speed; by default it is read from the TwoWheelActuator."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        from ..sim.actuators import TwoWheelActuator
        w = simulator.world
        self.distance = args.float("distance", 1.0)
        self.penalty = args.float("collision_penalty", 0.2)
        self.window = max(1, int(round(args.float("window", 5.0) / w.dt)))
        wheels = simulator.robot.actuator_by_type(TwoWheelActuator)
        self.max_speed = args.float("max_speed", wheels.max_speed if wheels is not None else 0.1)
        self.trail = [w.robot_pos.copy()]

    def velocity(self) -> np.ndarray:
        """(worlds, robots, 2), 1 long at top speed."""
        w = self.simulator.world
        return (self.trail[-1] - self.trail[0]) / (self.window * w.dt * self.max_speed)

    def update(self, simulator):
        w = simulator.world
        self.trail.append(w.robot_pos.copy())
        if len(self.trail) > self.window + 1:
            self.trail.pop(0)
        v = self.velocity()
        x, y = v[..., 0], v[..., 1]
        agree = np.clip(x[:, :, None] * x[:, None, :] + y[:, :, None] * y[:, None, :], 0, 1)
        others = np.maximum(w.robot_active.sum(-1) - 1, 1)[:, None]
        s = np.where(pairwise(w) < self.distance, agree, 0.0).sum(-1) / others
        self.robot_total += np.where(w.robot_active, s - self.penalty * w.collided, 0.0) / w.steps


def largest_group(linked: np.ndarray) -> np.ndarray:
    """(E, N): which robots belong to the largest connected group of their world, given which
    pairs are linked (E, N, N). Groups of equal size: the one with the lowest robot index."""
    E, N, _ = linked.shape
    reach = linked | np.eye(N, dtype=bool)[None]
    for _ in range(max(1, int(np.ceil(np.log2(max(N, 2)))))):
        reach = np.matmul(reach.astype(np.float32), reach.astype(np.float32)) > 0
    return reach[np.arange(E), reach.sum(-1).argmax(-1)]


@register("evaluation")
class DispersionEvaluationFunction(_PerRobotEvaluationFunction):
    """Keeping apart. Every step each robot scores the gap to its closest neighbour: 0 when they
    touch, 1 at ``distance`` (1.0) or farther, and nothing while it touches a wall. With
    ``link`` above 0 the swarm also has to stay in touch: robots closer than ``link`` can talk to
    each other, and only the robots of the largest group connected in this way score. The
    fitness is the average over robots and steps, between 0 and 1."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.distance = args.float("distance", 1.0)
        self.link = args.float("link", 0.0)

    def update(self, simulator):
        w = simulator.world
        d = pairwise(w)
        touching = 2 * w.robot_radius
        nearest = d.min(-1)
        s = np.clip((nearest - touching) / (self.distance - touching), 0, 1)
        ok = w.robot_active & ~w.collided
        if self.link > 0:
            ok &= largest_group(d < self.link)
        self.robot_total += np.where(ok, s, 0.0) / w.steps


@register("evaluation")
class CollectiveTransportEvaluationFunction(EvaluationFunction):
    """For a CollectiveTransportEnvironment. Every step the swarm scores how much of the way to
    the target the object has covered (0 where it started or farther, 1 once its centre is
    inside the target), plus ``contact`` (0.1) times the share of the robots touching it, which
    tells early generations that the object matters. Divided by the number of steps, so faster
    transport scores more."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.contact = args.float("contact", 0.1)

    def update(self, simulator):
        w, env = simulator.world, simulator.environment
        way = np.maximum(env.start_distance - env.target_radius, 1e-6)
        progress = np.clip((env.start_distance - env.distance()) / way, 0, 1)
        share = env.pushing().sum(-1) / np.maximum(w.robot_active.sum(-1), 1)
        self.total += (progress + self.contact * share) / w.steps


@register("evaluation")
class HuntingEvaluationFunction(EvaluationFunction):
    """The predators' side of a PredatorPreyEnvironment: the number of catches, plus a hint worth
    at most ``approach`` (1) per trial for how close the predators stay to their closest prey (1
    when touching, 0 at ``distance``, by default half the arena's width). Every predator can be
    scored on its own: predators that catch a prey together share it."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        self.approach = args.float("approach", 1.0)
        self.distance = args.float("distance", w.width / 2)
        self.close = np.zeros((w.num_envs, w.num_robots))

    def update(self, simulator):
        w, k = simulator.world, simulator.environment.n_predators
        nearest = pairwise(w)[:, :k, k:].min(-1)
        touching = 2 * w.robot_radius
        near = np.clip(1 - (nearest - touching) / (self.distance - touching), 0, 1)
        self.close[:, :k] += near / (w.steps * k)

    def robot_fitness(self):
        env = self.simulator.environment
        return np.where(env.hunts, env.catches, 0.0) + self.approach * self.close

    def fitness(self):
        return self.total + self.robot_fitness().sum(-1)


@register("evaluation")
class EvasionEvaluationFunction(EvaluationFunction):
    """The prey's side of a PredatorPreyEnvironment. Each prey scores the share of the trial it is
    in the game, minus ``penalty`` (1) every time it is caught, minus ``wall_penalty`` (0.5) times
    the share of the trial it spends touching a wall or another robot. The fitness is the
    average over the prey."""

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        w = simulator.world
        self.penalty = args.float("penalty", 1.0)
        self.wall_penalty = args.float("wall_penalty", 0.5)
        self.alive = np.zeros((w.num_envs, w.num_robots))

    def update(self, simulator):
        w, env = simulator.world, simulator.environment
        self.alive += np.where(w.robot_active & ~env.hunts, 1 - self.wall_penalty * w.collided, 0.0) / w.steps

    def robot_fitness(self):
        env = self.simulator.environment
        return np.where(env.hunts, 0.0, self.alive - self.penalty * env.catches)

    def fitness(self):
        env = self.simulator.environment
        return self.total + self.robot_fitness().sum(-1) / (~env.hunts).sum()
