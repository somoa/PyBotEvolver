"""Swarm tasks: collective transport and predator-prey worlds, and the sensors that flocking
and hunting need. The matching fitness functions are in ``evolution/swarm.py``.

Flocking and dispersion need no world of their own: they use :class:`ScatteredEnvironment`.
"""
from __future__ import annotations

import numpy as np

from ..registry import register
from .environments import Environment
from .geometry import pairwise_distances, wrap_pi
from .sensors import RobotSensor, Sensor


def pairwise(w):
    """Distances between the robots (E, N, N), infinite to itself and to robots that do not exist."""
    d = pairwise_distances(w.robot_pos, w.robot_pos, w.java_math)
    real = w.robot_active[:, :, None] & w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
    return np.where(real, d, np.inf)


# ------------------------------------------------------------------------------- sensors
@register("sensor")
class RobotHeadingSensor(Sensor):
    """Where the neighbours are heading, seen from the robot. Two values between -1 and 1: the
    forward and the leftward part of the average heading of the robots within ``range`` (1.0).
    (1, 0) means they all face the same way as the robot, (0, 1) that they face its left, and
    (0, 0) that there is nobody around or that they face all ways. ``noise`` (0) is the
    standard deviation, in degrees, of the error in each neighbour's heading."""

    nn_values = 2
    limits = (-1.0, 1.0)

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.n_values = 2
        self.range = args.float("range", 1.0)
        self.noise = np.radians(args.float("noise", 0.0))
        self.readings = np.zeros((world.num_envs, world.num_robots, 2))

    def update(self) -> None:
        w = self.world
        near = pairwise(w) < self.range
        rel = w.robot_ori[:, None, :] - w.robot_ori[:, :, None]          # heading of j seen from i
        if self.noise > 0:
            rel = rel + w.rng.standard_normal(rel.shape) * self.noise
        n = np.maximum(near.sum(-1), 1)
        self.readings = np.stack([np.where(near, np.cos(rel), 0.0).sum(-1) / n,
                                  np.where(near, np.sin(rel), 0.0).sum(-1) / n], -1)


@register("sensor")
class TeamRobotSensor(RobotSensor):
    """A RobotSensor for one team only: ``team=own`` (default) senses team mates, ``team=other``
    the robots of every other team. In a PredatorPreyEnvironment the teams are the predators
    and the prey."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        team = (args.str("team", "own") or "own").lower()
        if team not in ("own", "other"):
            raise ValueError(f"TeamRobotSensor: team must be own or other, not {team!r}")
        self.other = team == "other"

    def targets(self):
        w = self.world
        same = w.robot_team[:, :, None] == w.robot_team[:, None, :]
        valid = w.robot_active[:, None, :] & ~np.eye(w.num_robots, dtype=bool)[None]
        return w.robot_pos, valid & (~same if self.other else same)


# ------------------------------------------------------------------------------- transport
@register("environment")
class CollectiveTransportEnvironment(Environment):
    """A heavy round object that the robots have to push into a target zone together.

    The object is a prey (sensed by ``PreySensor``) and the target a nest (``NestSensor``). It
    only moves while at least ``robots_needed`` (3) robots touch it. Every sample puts the
    target, the object and the robots at random places.

    Parameters: ``object_radius`` (0.2), ``target_radius`` (0.4), ``min_distance`` (1.2, from the
    object to the target at the start), ``margin`` (0.3; the object starts one more robot
    length away from the walls, so that robots can get behind it), plus the usual ``width``,
    ``height``, ``steps`` and ``arena``. The statistic ``delivered`` is 1 once the centre of
    the object has been inside the target.
    """

    TRIES = 40

    def __init__(self, world, args):
        super().__init__(world, args)
        self.object_radius = args.float("object_radius", 0.2)
        self.robots_needed = args.int("robots_needed", 3)
        self.target_radius = args.float("target_radius", 0.4)
        self.min_distance = args.float("min_distance", 1.2)
        self.margin = args.float("margin", 0.3)
        self.start_distance = np.ones(world.num_envs)

    def setup(self) -> None:
        super().setup()
        w, T = self.world, self.TRIES
        half = np.array([w.width / 2, w.height / 2]) - self.margin
        room = half - self.object_radius - 2 * w.robot_radius
        if np.any(room <= 0):
            raise ValueError("CollectiveTransportEnvironment: the arena is too small for the object")
        u = w.per_world_uniform((T * 4 + w.num_robots * T * 3,))
        worlds = np.arange(w.num_envs)
        # the first random layout with the object far enough from the target, or else the farthest
        cand = u[:, :T * 4].reshape(w.num_envs, T, 2, 2) * 2 - 1
        target, thing = cand[:, :, 0] * half, cand[:, :, 1] * room
        apart = np.linalg.norm(target - thing, axis=-1)
        pick = np.argmax(np.minimum(apart, self.min_distance), axis=1)
        target, thing = target[worlds, pick], thing[worlds, pick]
        # each robot takes the first of its places that is not on top of the object
        spots = u[:, T * 4:].reshape(w.num_envs, w.num_robots, T, 3)
        pos = (spots[..., :2] * 2 - 1) * half
        clear = np.linalg.norm(pos - thing[:, None, None], axis=-1) > self.object_radius + 2 * w.robot_radius
        e, n = np.meshgrid(worlds, np.arange(w.num_robots), indexing="ij")
        k = np.argmax(clear, axis=-1)
        self.place_robots(pos[e, n, k], spots[e, n, k, 2] * 2 * np.pi)
        w.allocate_prey(1, self.object_radius, float(self.robots_needed))
        w.prey_pos[:, 0] = thing
        w.prey_active[:] = True
        w.add_nests(target[:, None], self.target_radius)
        self.start_distance = self.distance()
        self.delivered = self.counter("delivered")

    def distance(self) -> np.ndarray:
        """Distance from the centre of the object to the centre of the target, (worlds,)."""
        w = self.world
        return np.linalg.norm(w.prey_pos[:, 0] - w.nest_pos[:, 0], axis=-1)

    def pushing(self) -> np.ndarray:
        """(worlds, robots): which robots touch the object. Broken ones do not push."""
        w = self.world
        d = np.linalg.norm(w.robot_pos - w.prey_pos[:, :1], axis=-1)
        return w.robot_active & w.robot_working & (d < w.robot_radius + w.prey_radius + 0.01)

    def update(self) -> None:
        np.maximum(self.delivered, self.distance() < self.target_radius, out=self.delivered)


# ------------------------------------------------------------------------------- predator-prey
@register("environment")
class PredatorPreyEnvironment(Environment):
    """Predators hunt prey, and both are robots. The first ``predators`` (3) robots of the swarm
    are the predators (team 1, red) and the rest are the prey (team 2, blue). A prey is caught
    when ``catchers`` (1) predators are within ``catch_distance`` (0.03) of touching it.

    * ``prey_behaviour=flee`` (default): the prey follow a fixed rule instead of the controller.
      They run from the predators within ``flee_range`` (1.0) and keep off the walls.
      ``prey_behaviour=controller`` lets the controller drive them, so that they can learn too.
    * ``prey_speed`` (1.0): speed of the prey, relative to the predators' top speed.
    * ``respawn`` (1): a caught prey reappears far from the predators. With 0 it is out.
    * ``min_distance`` (1.0): the prey start at least this far from every predator, if there is room.
    * ``margin`` (0.3) keeps the starting places away from the edges.

    The statistic ``caught`` counts catches. ``catches`` (worlds, robots) says how many times
    each prey was caught and how many catches each predator made, shared between the catchers.
    """

    PREDATOR, PREY = 1, 2
    TRIES = 20

    def __init__(self, world, args):
        super().__init__(world, args)
        self.n_predators = args.int("predators", 3)
        self.catchers = max(1, args.int("catchers", 1))
        self.catch_distance = args.float("catch_distance", 0.03)
        self.behaviour = (args.str("prey_behaviour", "flee") or "flee").lower()
        if self.behaviour not in ("flee", "controller"):
            raise ValueError(f"prey_behaviour must be flee or controller, not {self.behaviour!r}")
        self.flee_range = args.float("flee_range", 1.0)
        self.prey_speed = args.float("prey_speed", 1.0)
        self.respawn = not args.flag_is_false("respawn")
        self.min_distance = args.float("min_distance", 1.0)
        self.margin = args.float("margin", 0.3)

    def setup(self) -> None:
        super().setup()
        w = self.world
        if not 0 < self.n_predators < w.num_robots:
            raise ValueError(f"predators={self.n_predators} leaves no predators or no prey among {w.num_robots} robots")
        if self.catchers > self.n_predators:
            raise ValueError(f"catchers={self.catchers} is more than the {self.n_predators} predators")
        self.hunts = np.arange(w.num_robots) < self.n_predators
        w.robot_team[:] = np.where(self.hunts, self.PREDATOR, self.PREY)
        plain = ~w.body_color.any(-1)               # robots whose colour nobody has chosen
        w.body_color[:] = np.where(plain[..., None], np.where(self.hunts[:, None], (0.85, 0.2, 0.15), (0.2, 0.45, 0.9)),
                                   w.body_color)
        self.half = np.array([w.width / 2, w.height / 2]) - self.margin
        u = w.per_world_uniform((w.num_robots, self.TRIES + 1, 2))
        pos = (u[:, :, 0] * 2 - 1) * self.half
        predators = pos[:, :self.n_predators]
        for n in range(self.n_predators, w.num_robots):
            pos[:, n] = self._far_from(predators, w.robot_active[:, :self.n_predators], u[:, n, 1:])
        self.place_robots(pos, w.per_world_uniform((w.num_robots,)) * 2 * np.pi)
        self.catches = np.zeros((w.num_envs, w.num_robots))
        self.caught = self.counter("caught")
        from .actuators import TwoWheelActuator
        wheels = self.robot.actuator_by_type(TwoWheelActuator)
        if wheels is None and self.behaviour == "flee":
            raise ValueError("prey_behaviour=flee needs robots with a TwoWheelActuator")
        self.top_speed = wheels.max_speed if wheels is not None else 0.0

    def _far_from(self, predators, exist, u) -> np.ndarray:
        """The first of the random places (M, tries, 2) at least ``min_distance`` from every
        predator (M, predators, 2), or else the one farthest from them -> (M, 2)."""
        cand = (u * 2 - 1) * self.half
        d = np.linalg.norm(cand[:, :, None] - predators[:, None], axis=-1)
        d = np.where(exist[:, None], d, np.inf).min(-1)
        return cand[np.arange(len(cand)), np.argmax(np.minimum(d, self.min_distance), axis=1)]

    def update(self) -> None:
        w, k = self.world, self.n_predators
        d = pairwise_distances(w.robot_pos[:, :k], w.robot_pos[:, k:], w.java_math)      # (E, predators, prey)
        hunting = w.robot_active[:, :k] & w.robot_working[:, :k]
        real = hunting[:, :, None] & w.robot_active[:, None, k:]
        holds = real & (d < 2 * w.robot_radius + self.catch_distance)
        n = holds.sum(1)
        caught = n >= self.catchers
        if np.any(caught):
            self.catches[:, k:] += caught
            self.catches[:, :k] += np.where(caught[:, None], holds / np.maximum(n, 1)[:, None], 0.0).sum(-1)
            self.caught += caught.sum(-1)
            e, p = np.nonzero(caught)
            if self.respawn:
                w.robot_pos[e, k + p] = self._far_from(w.robot_pos[e, :k], w.robot_active[e, :k],
                                                       w.rng.random((len(e), self.TRIES, 2)))
                w.robot_ori[e, k + p] = w.rng.random(len(e)) * 2 * np.pi - np.pi
            else:
                from .world import FAR_AWAY
                w.robot_active[e, k + p] = False
                w.robot_pos[e, k + p] = FAR_AWAY
        # the wheel speeds set here move the robots in the next step
        if self.behaviour == "flee":
            self._flee()
        w.wheel[:, k:] *= self.prey_speed

    def _flee(self) -> None:
        w, k = self.world, self.n_predators
        pos = w.robot_pos[:, k:]
        ori = w.robot_ori[:, k:]
        away = pos[:, :, None] - w.robot_pos[:, None, :k]                               # (E, prey, predators, 2)
        d = np.linalg.norm(away, axis=-1)
        near = w.robot_active[:, None, :k] & (d < self.flee_range)
        push = np.where(near[..., None], away / np.maximum(d, 1e-6)[..., None] ** 3, 0.0).sum(2) * 0.25
        # walls push back within 0.4 m, whether or not they are drawn
        half = np.array([w.width / 2, w.height / 2])
        for side in (-1, 1):
            gap = np.maximum(half - side * pos - w.robot_radius, 0.02)
            push -= side * np.where(gap < 0.4, 0.1 / gap, 0.0)
        ahead = np.stack([np.cos(ori), np.sin(ori)], -1)
        want = push + 0.3 * ahead                                                        # keeps its course when calm
        turn = wrap_pi(np.arctan2(want[..., 1], want[..., 0]) - ori)
        alarm = near.any(-1)
        speed = np.where(alarm, 1.0, 0.4)                                                # grazes until it sees one
        spin = np.clip(1.5 * turn, -1, 1)
        w.wheel[:, k:, 0] = self.top_speed * speed * np.clip(np.cos(turn) - spin, -1, 1)
        w.wheel[:, k:, 1] = self.top_speed * speed * np.clip(np.cos(turn) + spin, -1, 1)
