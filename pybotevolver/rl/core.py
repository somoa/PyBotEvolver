"""The engine behind every reinforcement learning environment of PyBotEvolver.

:class:`RobotSimulation` runs ``num_envs`` copies of an experiment side by side, like
evolution does, and exposes the robots of chosen *learning groups* as agents: it returns
their observations (the network inputs), takes their actions (the network outputs) and
gives them rewards. Robots of the other groups keep following their own policies, which
may be evolved networks, trained policies, or models that are being trained elsewhere.

All episodes have the experiment's number of steps and run in lock-step, so they all end
together; the next ``reset`` builds fresh worlds from new seeds.

Actions use the range [-1, 1] that RL libraries expect and are turned into the network
outputs in [0, 1] that the actuators read (0 -> full speed backwards, 1 -> full speed
forwards for a wheel).
"""
from __future__ import annotations

from functools import cached_property
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from ..config import Args, Config
from ..registry import _ensure_loaded


def rl_config(config: Config) -> Config:
    """A copy of ``config`` whose controller is a :class:`PolicyController`.

    An experiment written for evolution (a NeuralNetworkController) becomes a single group
    of robots, with the same network inputs and outputs, driven by a policy to train.
    """
    cfg = config.copy()
    ctrl = cfg.get("--controllers")
    if ctrl is not None and (ctrl.classname() or "").split(".")[-1] == "PolicyController":
        return cfg
    new = Args("classname=PolicyController")
    net = ctrl.sub("network") if ctrl is not None else None
    io = Args()
    for key in ("inputs", "outputs"):
        if net is not None and net.get(key) is not None:
            io.set(key, net.str(key))
        else:
            io.set(key, "auto")
    new.set("network", io)
    cfg["--controllers"] = new
    return cfg


class RobotSimulation:
    """Batched multi-agent view of an experiment.

    ``learn``: names of the groups whose actions come from outside (default: every group
    whose policy is trainable and has not been trained, or the only group). ``num_envs``: how
    many worlds run side by side. ``seed``: seeds the episodes. Results have the shapes of Gymnasium's
    vector environments, in a dict with one entry for each learning group.
    """

    def __init__(self, config: Config, num_envs: int = 16, learn: Optional[Sequence[str]] = None, seed: int = 0,
                 steps: Optional[int] = None):
        _ensure_loaded()
        self.config = rl_config(config)
        self.num_envs = int(num_envs)
        self.steps_override = steps
        self.rng = np.random.default_rng(seed)
        self.sim = None
        self._renderers: Dict[int, object] = {}
        self._policy_overrides: Dict[str, object] = {}
        self._build(seeds=[int(config.random_seed)] * self.num_envs, noise_seed=seed)
        groups = self.controller.groups
        if learn is None:
            learn = [g.name for g in groups if g.policy.trainable and not g.policy.ready and g.size]
            if not learn and len(groups) == 1:
                learn = [groups[0].name]
        self.learn: List[str] = list(learn)
        for name in self.learn:
            if not self.controller.group(name).size:  # raises for unknown names
                raise ValueError(f"Robot group {name!r} has no robots to train")
        self.episode = 0
        self.t = 0
        self.last_fitness: Optional[np.ndarray] = None
        self.last_returns: Dict[str, np.ndarray] = {}

    # -- construction ----------------------------------------------------------------------
    def _build(self, seeds, noise_seed) -> None:
        from ..sim.simulator import Simulator
        from .rewards import create_reward
        from ..evolution.evaluation import create_evaluation
        self.sim = Simulator(self.config, seeds, noise_seed=int(noise_seed), steps=self.steps_override)
        ctrl = self.sim.controller
        for name, policy in self._policy_overrides.items():
            ctrl.set_policy(name, policy)
        self.rewards = {}
        for g in ctrl.groups:
            r = create_reward(self.sim, g, g.args.sub("reward"))
            self.rewards[g.name] = r
            self.sim.add_callback(r)
        ev_args = self.config.get("--evaluation")
        self.evaluation = create_evaluation(self.sim, ev_args) if ev_args is not None else None
        if self.evaluation is not None:
            self.sim.add_callback(self.evaluation)
        self._returns = {g.name: np.zeros((self.num_envs, g.size)) for g in ctrl.groups}

    @property
    def controller(self):
        return self.sim.controller

    @property
    def world(self):
        return self.sim.world

    @property
    def steps(self) -> int:
        return self.sim.steps

    @property
    def n_inputs(self) -> int:
        return self.controller.n_inputs

    @property
    def n_outputs(self) -> int:
        return self.controller.n_outputs

    def group(self, name: str):
        return self.controller.group(name)

    def group_size(self, name: str) -> int:
        return self.group(name).size

    @cached_property
    def single_observation_space(self):
        """What one robot observes, as a Gymnasium space."""
        import gymnasium as gym
        return gym.spaces.Box(-np.inf, np.inf, (self.n_inputs,), np.float32)

    @cached_property
    def single_action_space(self):
        """What one robot decides, as a Gymnasium space."""
        import gymnasium as gym
        return gym.spaces.Box(-1.0, 1.0, (self.n_outputs,), np.float32)

    def set_policy(self, name: str, policy) -> None:
        """Make group ``name`` follow ``policy`` from now on (kept across episodes). Used
        to let one group act with a model that another trainer is updating."""
        self._policy_overrides[name] = policy
        self.controller.set_policy(name, policy)

    # -- episodes ----------------------------------------------------------------------------
    def reset(self, seed: Union[int, Sequence[Optional[int]], None] = None):
        """Start a new episode in every world. Returns ``(obs, infos)``, the observations of the learning groups and
        an empty dict. One ``seed`` decides this episode and all that follow; a list gives each world its own."""
        if seed is not None and np.ndim(seed) == 0:
            self.rng, seed = np.random.default_rng(int(seed)), None
        if seed is None:
            seed = [None] * self.num_envs
        elif len(seed) != self.num_envs:
            raise ValueError(f"There are {self.num_envs} worlds and {len(seed)} seeds")
        drawn = self.rng.integers(0, 2 ** 62, size=self.num_envs)
        self._build(seeds=[int(d if s is None else s) for s, d in zip(seed, drawn)],
                    noise_seed=int(self.rng.integers(0, 2 ** 31)))
        self.t = 0
        self.sim.sense()
        return self._observations(), {}

    def _observations(self) -> Dict[str, np.ndarray]:
        obs = self.controller.observe().astype(np.float32)
        obs[~self.world.robot_active] = 0.0
        return {name: obs[:, self.group(name).index] for name in self.learn}

    def active(self, name: str) -> np.ndarray:
        """(num_envs, group robots): False for robots that do not exist in a world."""
        return self.world.robot_active[:, self.group(name).index]

    def step(self, actions: Dict[str, np.ndarray]):
        """Apply ``actions[group]`` (num_envs, group robots, outputs) in [-1, 1] for every
        learning group and advance one step.

        Returns ``(obs, rewards, terminations, truncations, infos)``. The first three are dicts with an
        array (num_envs, group robots...) per learning group. ``terminations`` marks the robots that were
        taken out of their world. ``truncations`` (num_envs,) is True at the last step of the episode,
        when ``infos`` has ``fitness`` (the experiment's fitness per world) and ``returns`` (the summed
        rewards of every group).
        """
        ctrl = self.controller
        for name in self.learn:
            a = np.asarray(actions[name], dtype=float).reshape(self.num_envs, self.group_size(name), self.n_outputs)
            ctrl.set_actions(name, np.clip((a + 1.0) * 0.5, 0.0, 1.0))
        ctrl.control_step()
        alive = self.world.robot_active.copy()
        self.sim.act()
        self.t += 1
        done = self.t >= self.steps
        rewards = {}
        for g in ctrl.groups:
            r = self.rewards[g.name].rewards(done)
            r = np.where(alive[:, g.index], r, 0.0)      # a robot also gets the reward of the step that ended it
            self._returns[g.name] += r
            if g.name in self.learn:
                rewards[g.name] = r.astype(np.float32)
        info = {}
        if done:
            self.episode += 1
            if self.evaluation is not None:
                self.last_fitness = np.asarray(self.evaluation.fitness(), dtype=float).copy()
                info["fitness"] = self.last_fitness
            self.last_returns = {k: v.copy() for k, v in self._returns.items()}
            info["returns"] = self.last_returns
        # after the last step, this is the state the episode ended in (used to bootstrap at the time limit)
        self.sim.sense()
        gone = {name: ~self.active(name) for name in self.learn}
        return self._observations(), rewards, gone, np.full(self.num_envs, done), info

    # -- pictures ------------------------------------------------------------------------------
    def render(self, world: int = 0) -> np.ndarray:
        """The state of one world as a picture: an array (height, width, 3) of bytes."""
        from ..viewer import Renderer
        picture = self._renderers.get(world)
        if picture is None or picture.sim is not self.sim:
            picture = self._renderers[world] = Renderer(self.sim, self.evaluation, world=world)
        return picture.frame()
