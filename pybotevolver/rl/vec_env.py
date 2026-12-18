"""A Stable-Baselines3 vectorized environment over many worlds and robots."""
from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from ..config import Config
from .core import RobotSimulation


class RobotVecEnv(VecEnv):
    """Every robot of one group, in every world, is one sub-environment: with 64 worlds of
    5 robots, SB3 sees 320 environments that all share one policy. One ``step`` advances
    all the worlds at once.

    The other groups of robots keep following their own policies. Episodes end together at
    the experiment's last step; they are reported as truncated (``TimeLimit.truncated``)
    with the ``terminal_observation``, so algorithms bootstrap from the value of the last
    state, and new worlds are built at once.

    ``info`` of every sub-environment carries ``fitness`` (the experiment's fitness of its
    world) at the end of an episode.
    """

    def __init__(self, config: Config, worlds: int = 16, group: Optional[str] = None, seed: int = 0,
                 simulation: Optional[RobotSimulation] = None, steps: Optional[int] = None):
        if simulation is None:
            learn = None if group is None else [group]
            simulation = RobotSimulation(config, worlds=worlds, learn=learn, seed=seed, steps=steps)
        self.simulation = simulation
        if group is None:
            if len(simulation.learn) != 1:
                raise ValueError(f"Several groups can learn ({simulation.learn}); pick one with group=...")
            group = simulation.learn[0]
        elif group not in simulation.learn:
            simulation.learn = [group]
        self.group = group
        self.n_worlds = simulation.n_worlds
        self.n_robots = simulation.group_size(group)
        self.render_mode = None
        super().__init__(self.n_worlds * self.n_robots, simulation.observation_space(), simulation.action_space())
        self._actions = None
        self._seeds: Optional[Sequence[int]] = None

    # -- VecEnv interface ----------------------------------------------------------------
    def reset(self):
        obs = self.simulation.reset(self._seeds)
        self._seeds = None
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return obs[self.group].reshape(self.num_envs, -1)

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions)

    def step_wait(self):
        a = self._actions.reshape(self.n_worlds, self.n_robots, -1)
        obs, rewards, done, info = self.simulation.step({self.group: a})
        o = obs[self.group].reshape(self.num_envs, -1)
        r = rewards[self.group].reshape(-1)
        dones = np.full(self.num_envs, done)
        infos: List[dict] = [{} for _ in range(self.num_envs)]
        if done:
            fitness = np.repeat(info.get("fitness", np.zeros(self.n_worlds)), self.n_robots)
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = o[i]
                infos[i]["TimeLimit.truncated"] = True
                infos[i]["fitness"] = float(fitness[i])
            o = self.reset()
        return o, r, dones, infos

    def close(self) -> None:
        pass

    def seed(self, seed: Optional[int] = None):
        if seed is not None:
            self.simulation.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        return [getattr(self, attr_name)] * len(self._get_indices(indices))

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        setattr(self, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List[Any]:
        return [getattr(self, method_name)(*method_args, **method_kwargs)] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None) -> List[bool]:
        return [False] * len(self._get_indices(indices))

    def _get_indices(self, indices):
        if indices is None:
            return range(self.num_envs)
        if isinstance(indices, int):
            return [indices]
        return indices
