"""Rewards for reinforcement learning, built from PyBotEvolver's fitness functions.

The default reward of a robot group is the change of a fitness function from one step to
the next, so the rewards of an episode add up to that fitness and every task written for
evolution can be learned with RL. New reward functions register under the kind
``"reward"``; a group picks one with ``reward=(classname=..., ...)``. A ``classname`` that
names an evaluation function wraps it in a :class:`FitnessReward`.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import Args
from ..registry import register, lookup


class RewardFunction:
    """Gives every robot of one group a reward after each step.

    It is added to the simulator's callbacks, so :meth:`update` runs at the end of every
    step; :meth:`rewards` is then read once per step and returns (worlds, group robots).
    """

    def __init__(self, simulator, group, args: Args):
        self.simulator = simulator
        self.group = group
        self.args = args if args is not None else Args()
        self.scale = self.args.float("scale", 1.0)

    def update(self, simulator) -> None:
        pass

    def rewards(self, last_step: bool) -> np.ndarray:
        raise NotImplementedError

    def episode_fitness(self) -> Optional[np.ndarray]:
        """Fitness of the episode so far per world, for logging (or None)."""
        return None


@register("reward")
class FitnessReward(RewardFunction):
    """Reward from an evaluation function (``evaluation=(classname=...)``, or the
    experiment's ``--evaluation``).

    * ``mode=delta`` (default): the fitness gained during the step.
    * ``mode=final``: nothing until the last step, then the whole fitness.
    * ``sharing=team``: every robot of the group gets the gain of its world's fitness.
      ``sharing=robot``: each robot gets the gain of its own fitness, for evaluation
      functions that score robots one by one (``get_robot_fitness``). ``auto`` (default)
      uses ``robot`` when the evaluation function supports it.
    * ``scale``: multiplies the reward.
    """

    def __init__(self, simulator, group, args, evaluation_args: Optional[Args] = None):
        super().__init__(simulator, group, args)
        from ..evolution.evaluation import create_evaluation
        ev_args = self.args.sub("evaluation") or evaluation_args
        if ev_args is None:
            ev_args = simulator.config.get("--evaluation") or Args("classname=EmptyEvaluationFunction")
        self.evaluation = create_evaluation(simulator, ev_args)
        self.mode = (self.args.str("mode", "delta") or "delta").lower()
        sharing = (self.args.str("sharing", "auto") or "auto").lower()
        has_robot = self.evaluation.get_robot_fitness() is not None
        if sharing == "robot" and not has_robot:
            raise ValueError(f"{type(self.evaluation).__name__} does not score robots one by one; "
                             f"use sharing=team")
        self.per_robot = sharing == "robot" or (sharing == "auto" and has_robot)
        self._last = self._current()

    def _current(self) -> np.ndarray:
        if self.per_robot:
            return np.array(self.evaluation.get_robot_fitness()[:, self.group.index], dtype=float)
        f = np.asarray(self.evaluation.get_fitness(), dtype=float)
        return np.repeat(f[:, None], self.group.size, axis=1)

    def update(self, simulator):
        self.evaluation.update(simulator)

    def rewards(self, last_step):
        now = self._current()
        if self.mode == "final":
            r = now if last_step else np.zeros_like(now)
        else:
            r = now - self._last
        self._last = now
        return r * self.scale

    def episode_fitness(self):
        return np.asarray(self.evaluation.get_fitness(), dtype=float)


def create_reward(simulator, group, args: Optional[Args]) -> RewardFunction:
    """The reward of ``group``: ``args`` names a reward or an evaluation function; None
    means the change of the experiment's ``--evaluation``."""
    if args is None or not args.classname():
        return FitnessReward(simulator, group, args)
    name = args.classname()
    try:
        cls = lookup("reward", name)
    except KeyError:
        cls = None
    if cls is not None:
        return cls(simulator, group, args)
    # an evaluation function: its own arguments, plus mode/sharing/scale for the reward
    return FitnessReward(simulator, group, args, evaluation_args=args)
