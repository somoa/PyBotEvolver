"""Gymnasium and PettingZoo environments.

* :class:`RobotEnv`: one world, a ``gymnasium.Env``.
* :class:`RobotVectorEnv`: many worlds side by side, a ``gymnasium.vector.VectorEnv``. Much faster.
* :class:`RobotParallelEnv`: one world with an agent per robot, a PettingZoo ``ParallelEnv``.

They work with any library that speaks these standard interfaces (CleanRL, RLlib, TorchRL, Tianshou,
BenchMARL...). ``experiment`` is an experiment, or the path of its file.
"""
from __future__ import annotations

from typing import Optional, Sequence, Union

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from ..config import Config, load_config
from .core import RobotSimulation

FPS = 10        # steps of a simulation per second, unless the experiment changes --simulator time_delta


def _simulation(experiment: Union[Config, str], num_envs: int, learn, steps) -> RobotSimulation:
    if not isinstance(experiment, Config):
        experiment = load_config(experiment)
    return RobotSimulation(experiment, num_envs=num_envs, learn=learn, steps=steps)


def _metadata(env_class, simulation: RobotSimulation) -> dict:
    return dict(env_class.metadata, render_fps=max(1, round(1 / simulation.world.dt)))


def _check_render_mode(env, render_mode: Optional[str]) -> None:
    if render_mode not in (None, *env.metadata["render_modes"]):
        raise ValueError(f"render_mode must be None or one of {env.metadata['render_modes']}, not {render_mode!r}")
    env.render_mode = render_mode


class _CentralControl:
    """One agent controls all the robots of one group in a world: what :class:`RobotEnv` and
    :class:`RobotVectorEnv` have in common."""

    def _prepare(self, simulation: RobotSimulation, group: Optional[str]):
        """Set the group that learns, and return the spaces of its agent."""
        if group is None:
            if len(simulation.learn) != 1:
                raise ValueError(f"Several groups can learn ({simulation.learn}); pick one with group=...")
            group = simulation.learn[0]
        simulation.learn = [group]
        self.simulation, self.group = simulation, group
        n = simulation.group_size(group)
        return (gym.spaces.Box(-np.inf, np.inf, (n * simulation.n_inputs,), np.float32),
                gym.spaces.Box(-1.0, 1.0, (n * simulation.n_outputs,), np.float32))

    def _advance(self, actions: np.ndarray):
        """``(obs, rewards, truncations, infos)``, each with a row per world."""
        sim, E = self.simulation, self.simulation.num_envs
        active = sim.active(self.group)      # a copy, from before the step
        obs, rewards, _, truncations, infos = sim.step({self.group: np.asarray(actions, dtype=float).reshape(E, -1)})
        mean = np.where(active, rewards[self.group], 0).sum(-1) / np.maximum(active.sum(-1), 1)
        return obs[self.group].reshape(E, -1), mean, truncations, infos


class RobotEnv(_CentralControl, gym.Env):
    """A ``gymnasium.Env`` in which one agent controls all the robots of one group in a
    single world. The observation is the network inputs of those robots one after the
    other, the action their network outputs (in [-1, 1]) and the reward the mean of their
    rewards. With one robot this is the classic single-robot setting; with more it is a
    centralised controller for the group.

    With ``render_mode="rgb_array"``, :meth:`render` returns a picture of the arena.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, experiment: Union[Config, str], group: Optional[str] = None, steps: Optional[int] = None,
                 render_mode: Optional[str] = None):
        super().__init__()
        _check_render_mode(self, render_mode)
        self.observation_space, self.action_space = self._prepare(
            _simulation(experiment, 1, None if group is None else [group], steps), group)
        self.metadata = _metadata(type(self), self.simulation)

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        obs, _ = self.simulation.reset(seed=seed)
        return obs[self.group].reshape(-1), {}

    def step(self, action):
        obs, reward, truncations, infos = self._advance(action)
        info = {"fitness": float(infos["fitness"][0])} if "fitness" in infos else {}
        return obs[0], float(reward[0]), False, bool(truncations[0]), info

    def render(self):
        return self.simulation.render() if self.render_mode == "rgb_array" else None


class RobotVectorEnv(_CentralControl, VectorEnv):
    """A ``gymnasium.vector.VectorEnv`` of ``num_envs`` worlds that are simulated together, each like a
    :class:`RobotEnv`. ``gym.make_vec("pybotevolver/Phototaxis-v0", num_envs=64)`` makes one.

    All the worlds have the same number of steps, so their episodes end together. What happens then is up
    to ``autoreset_mode``, as in Gymnasium: ``NEXT_STEP`` (default) starts new ones in the following step,
    ``SAME_STEP`` at once, with the last observations in ``infos["final_obs"]``, and ``DISABLED`` leaves it
    to you. At the end of an episode ``infos["fitness"]`` has the experiment's fitness of every world
    (``infos["final_info"]["fitness"]`` with ``SAME_STEP``).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": FPS, "autoreset_mode": AutoresetMode.NEXT_STEP}

    def __init__(self, experiment: Union[Config, str], num_envs: int = 16, group: Optional[str] = None,
                 steps: Optional[int] = None, render_mode: Optional[str] = None,
                 autoreset_mode: Union[AutoresetMode, str] = AutoresetMode.NEXT_STEP):
        _check_render_mode(self, render_mode)
        self.num_envs, self.autoreset_mode = int(num_envs), AutoresetMode(autoreset_mode)
        self.single_observation_space, self.single_action_space = self._prepare(
            _simulation(experiment, self.num_envs, None if group is None else [group], steps), group)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)
        self.metadata = dict(_metadata(type(self), self.simulation), autoreset_mode=self.autoreset_mode)
        self._over = False

    def reset(self, *, seed: Union[int, Sequence[Optional[int]], None] = None, options=None):
        """Start new episodes. One ``seed`` decides them all; a list has one for each world."""
        mask = (options or {}).get("reset_mask")
        if mask is not None and not np.all(mask):
            raise ValueError("The worlds run in step with each other, so they can only be reset all together")
        super().reset(seed=seed if seed is None or np.ndim(seed) == 0 else None)
        self._over = False
        obs, _ = self.simulation.reset(seed=seed)
        return obs[self.group].reshape(self.num_envs, -1), {}

    def step(self, actions):
        nobody = np.zeros(self.num_envs, dtype=bool)
        if self._over:
            if self.autoreset_mode is AutoresetMode.DISABLED:
                raise RuntimeError("The episodes are over. Call reset()")
            obs, infos = self.reset()
            return obs, np.zeros(self.num_envs), nobody, nobody.copy(), infos
        obs, rewards, truncations, out = self._advance(actions)
        self._over = bool(truncations.all())
        infos = {}
        if self._over:
            if "fitness" in out:
                infos = {"fitness": out["fitness"], "_fitness": truncations.copy()}
            if self.autoreset_mode is AutoresetMode.SAME_STEP:
                infos = {"final_obs": obs, "_final_obs": truncations.copy(),
                         "final_info": infos, "_final_info": truncations.copy()}
                obs, _ = self.reset()
        return obs, rewards, nobody, truncations, infos

    def render(self):
        """A tuple with a picture of every world."""
        if self.render_mode != "rgb_array":
            return None
        return tuple(self.simulation.render(world) for world in range(self.num_envs))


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

    With ``render_mode="rgb_array"``, :meth:`render` returns a picture of the arena.
    """

    metadata = {"name": "pybotevolver_v0", "render_modes": ["rgb_array"], "render_fps": FPS}

    def __init__(self, experiment: Union[Config, str], learn=None, steps: Optional[int] = None,
                 render_mode: Optional[str] = None):
        _check_render_mode(self, render_mode)
        self.simulation = _simulation(experiment, 1, learn, steps)
        self.metadata = _metadata(type(self), self.simulation)
        self._where = {f"{name}_{i}": (name, k) for name in self.simulation.learn
                       for k, i in enumerate(self.simulation.group(name).index)}
        self.possible_agents = list(self._where)
        self.agents = []

    def observation_space(self, agent):
        return self.simulation.single_observation_space

    def action_space(self, agent):
        return self.simulation.single_action_space

    def group_of(self, agent: str) -> str:
        return self._where[agent][0]

    def _split(self, per_group):
        """{agent: its part} of arrays (1, robots, ...), one for each group."""
        return {a: per_group[g][0, k] for a, (g, k) in self._where.items() if a in self.agents}

    def reset(self, seed: Optional[int] = None, options=None):
        obs, _ = self.simulation.reset(seed=seed)
        self.agents = [a for a, (g, k) in self._where.items() if self.simulation.active(g)[0, k]]
        return self._split(obs), {a: {} for a in self.agents}

    def step(self, actions):
        sim = self.simulation
        per_group = {g: np.zeros((1, sim.group_size(g), sim.n_outputs)) for g in sim.learn}
        for a, act in actions.items():
            g, k = self._where[a]
            per_group[g][0, k] = act
        obs, rewards, gone, truncations, infos = sim.step(per_group)
        over = bool(truncations[0])
        out = (self._split(obs), {a: float(v) for a, v in self._split(rewards).items()},
               {a: bool(v) for a, v in self._split(gone).items()},       # such as a prey that was caught and does not come back
               {a: over for a in self.agents},
               {a: {"fitness": float(infos["fitness"][0])} if "fitness" in infos else {} for a in self.agents})
        self.agents = [] if over else [a for a in self.agents if not out[2][a]]
        return out

    def render(self):
        return self.simulation.render() if self.render_mode == "rgb_array" else None
