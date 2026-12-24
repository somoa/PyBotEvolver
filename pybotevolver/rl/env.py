"""Gymnasium and PettingZoo environments with one world at a time.

They are slower than :class:`~pybotevolver.rl.vec_env.RobotVecEnv`, which runs many
worlds per step, but work with any library that speaks these standard interfaces
(CleanRL, RLlib, TorchRL, Tianshou, BenchMARL...).
"""
from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np

from ..config import Config
from .core import RobotSimulation


class RobotEnv(gym.Env):
    """A ``gymnasium.Env`` in which one agent controls all the robots of one group in a
    single world. The observation is the network inputs of those robots one after the
    other, the action their network outputs (in [-1, 1]) and the reward the mean of their
    rewards. With one robot this is the classic single-robot setting; with more it is a
    centralised controller for the group.
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Config, group: Optional[str] = None, steps: Optional[int] = None):
        super().__init__()
        learn = None if group is None else [group]
        self.simulation = RobotSimulation(config, worlds=1, learn=learn, steps=steps)
        if group is None:
            if len(self.simulation.learn) != 1:
                raise ValueError(f"Several groups can learn ({self.simulation.learn}); pick one with group=...")
            group = self.simulation.learn[0]
        self.simulation.learn = [group]
        self.group = group
        n = self.simulation.group_size(group)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n * self.simulation.n_inputs,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n * self.simulation.n_outputs,), np.float32)

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.simulation.rng = np.random.default_rng(seed)
        obs = self.simulation.reset()
        return obs[self.group].reshape(-1), {}

    def step(self, action):
        a = np.asarray(action, dtype=float).reshape(1, self.simulation.group_size(self.group), -1)
        active = self.simulation.active(self.group)      # a copy, from before the step
        obs, rewards, done, info = self.simulation.step({self.group: a})
        r = float(rewards[self.group][active].mean()) if active.any() else 0.0
        out = {}
        if done and "fitness" in info:
            out["fitness"] = float(info["fitness"][0])
        return obs[self.group].reshape(-1), r, False, done, out


try:  # PettingZoo is optional
    from pettingzoo import ParallelEnv as _ParallelEnv
except ImportError:  # pragma: no cover
    _ParallelEnv = object


class RobotParallelEnv(_ParallelEnv):
    """A PettingZoo ``ParallelEnv``: every robot of every learning group is an agent, named
    ``<group>_<robot index>``. Each agent has its own observation, action and reward, so
    multi-agent algorithms (independent learners, MAPPO, QMIX...) can give the groups, or
    even every robot, its own policy. Robots that do not exist in an episode are left out
    of ``agents``, and those taken out during it are terminated.
    """

    metadata = {"name": "pybotevolver_v0", "render_modes": []}

    def __init__(self, config: Config, learn=None, steps: Optional[int] = None):
        self.simulation = RobotSimulation(config, worlds=1, learn=learn, steps=steps)
        self.possible_agents = [f"{name}_{i}" for name in self.simulation.learn
                                for i in self.simulation.group(name).index]
        self._where = {}
        for name in self.simulation.learn:
            for k, i in enumerate(self.simulation.group(name).index):
                self._where[f"{name}_{i}"] = (name, k)
        self._obs_space = self.simulation.observation_space()
        self._act_space = self.simulation.action_space()
        self.agents = []

    def observation_space(self, agent):
        return self._obs_space

    def action_space(self, agent):
        return self._act_space

    def group_of(self, agent: str) -> str:
        return self._where[agent][0]

    def _split(self, per_group):
        return {a: per_group[g][0, k] for a, (g, k) in self._where.items() if a in self.agents}

    def reset(self, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.simulation.rng = np.random.default_rng(seed)
        obs = self.simulation.reset()
        self.agents = [a for a, (g, k) in self._where.items() if self.simulation.active(g)[0, k]]
        return self._split(obs), {a: {} for a in self.agents}

    def step(self, actions):
        per_group = {}
        for g in self.simulation.learn:
            per_group[g] = np.zeros((1, self.simulation.group_size(g), self.simulation.n_outputs))
        for a, act in actions.items():
            g, k = self._where[a]
            per_group[g][0, k] = act
        obs, rewards, done, info = self.simulation.step(per_group)
        o = self._split(obs)
        r = {a: float(v) for a, v in self._split(rewards).items()}
        gone = {a for a in self.agents for g, k in [self._where[a]] if not self.simulation.active(g)[0, k]}
        term = {a: a in gone for a in self.agents}       # such as a prey that was caught and does not come back
        trunc = {a: done for a in self.agents}
        infos = {a: {} for a in self.agents}
        self.agents = [] if done else [a for a in self.agents if a not in gone]
        return o, r, term, trunc, infos
