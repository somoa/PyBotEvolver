"""The simulation loop (port of ``simulation.Simulator``) over a batch of worlds."""
from __future__ import annotations

import os
from typing import Callable, List, Optional, Sequence, Union

import numpy as np

from ..config import Config
from ..registry import lookup, load_plugins, _ensure_loaded
from .collisions import handle_collisions
from .failures import Failures
from .robots import create_robot
from .variation import Variation
from .world import World


def world_seeds(seed: Union[int, Sequence[int]], num_envs: Optional[int] = None) -> List[int]:
    """The seed of every world. One number is the seed of a single world, and makes as many as it takes for more."""
    if np.ndim(seed) == 0:
        if num_envs in (None, 1):
            return [int(seed)]
        return np.random.default_rng(int(seed)).integers(0, 2 ** 62, size=num_envs).tolist()
    seeds = [int(s) for s in seed]
    if not seeds or num_envs not in (None, len(seeds)):
        raise ValueError(f"There are {num_envs or 0} worlds and {len(seeds)} seeds")
    return seeds


class Simulator:
    """Runs ``len(seeds)`` independent worlds of the same experiment in lock-step.

    ``seeds`` drive each world's initial conditions (prey placement, robot counts...);
    worlds with equal seeds start identically. ``noise_seed`` seeds the random
    numbers during the run (wheel noise, pick failures, prey respawn positions), which the worlds of
    this simulator share with each other, and with no other simulator.
    """

    def __init__(self, config: Config, seeds: Sequence[int], sample_index: Optional[Sequence[int]] = None,
                 noise_seed: Optional[int] = None, steps: Optional[int] = None):
        self.config = config
        self._steps = steps
        self._genomes = None
        self.callbacks: List = []
        self._build(seeds, sample_index, noise_seed)

    def _build(self, seeds, sample_index, noise_seed) -> None:
        from ..controllers.controllers import create_controller
        config, steps = self.config, self._steps
        _ensure_loaded()
        load_plugins(config)
        sim_args = config.get("--simulator")
        dt = sim_args.float("time_delta", 0.1) if sim_args is not None else 0.1
        seeds = list(seeds)
        noise_seed = int(noise_seed if noise_seed is not None else seeds[0]) & 0xFFFFFFFF
        self._noise_seed = noise_seed
        rng = np.random.default_rng(noise_seed)
        self.world = World(len(seeds), seeds, sample_index, rng=rng, dt=dt)
        # folder of the experiment file, used to find files named relative to it
        self.world.source_dir = (os.path.dirname(os.path.abspath(config.source))
                                 if getattr(config, "source", None) else os.getcwd())
        self.world.java_math = sim_args.bool("java_math") if sim_args is not None else False
        env_args = config["--environment"]
        self.environment = lookup("environment", env_args.classname() or "EmptyEnvironment")(self.world, env_args)
        if steps is not None:
            self.world.steps = int(steps)
        self.robot = create_robot(self.world, config["--robots"])
        variation = config.get("--variation")
        self.variation = Variation(self.world, self.robot, variation) if variation is not None else None
        self.controller = create_controller(self.world, self.robot, config.get("--controllers"))
        self.environment.robot = self.robot
        self.environment.setup()
        failures = config.get("--failures")
        self.failures = Failures(self.world, self.robot, failures) if failures is not None else None

    def reset(self, seed: Union[int, Sequence[int], None] = None) -> None:
        """Start a new trial in every world, with the same genomes. ``seed`` picks the layouts, as in
        :func:`~pybotevolver.make_simulator`. Without one they are new, and follow from the seed before.

        :attr:`world`, :attr:`robot`, :attr:`environment` and :attr:`controller` are new objects afterwards.
        Callbacks with a ``reset`` method, such as evaluation functions, start from zero."""
        if seed is None:
            seeds = np.random.default_rng([self._noise_seed, 0x4E57]).integers(0, 2 ** 62, size=self.num_envs).tolist()
            noise = seeds[0]
        else:
            seeds = world_seeds(seed, self.num_envs)
            noise = seed if np.ndim(seed) == 0 else None
        self._build(seeds, None, noise)
        if self._genomes is not None:
            self.controller.set_genomes(self._genomes)
        for cb in self.callbacks:
            if hasattr(cb, "reset"):
                cb.reset(self)

    @property
    def num_envs(self) -> int:
        """How many worlds run side by side."""
        return self.world.num_envs

    @property
    def steps(self) -> int:
        return self.world.steps

    @property
    def genome_length(self) -> int:
        return self.controller.genome_length

    def set_genomes(self, genomes: np.ndarray) -> None:
        self._genomes = genomes
        self.controller.set_genomes(genomes)

    def add_callback(self, cb) -> None:
        self.callbacks.append(cb)

    def step(self) -> None:
        self.sense()
        self.controller.control_step()
        self.act()

    def sense(self) -> None:
        """First part of a step: update every sensor reading."""
        self.robot.update_sensors()
        if self.variation is not None:
            self.variation.after_sensing()
        if self.failures is not None:
            self.failures.after_sensing()

    def act(self) -> None:
        """Second part of a step, after the controller has chosen its outputs: apply the
        actuators, update the environment, resolve collisions and run the callbacks.

        Reinforcement learning environments call :meth:`sense`, set the actions and call
        :meth:`act`, so that observations and actions line up with ``step()``.
        """
        w = self.world
        if self.failures is not None:
            self.failures.before_acting()
        self.robot.update_actuators()
        if self.variation is not None:
            self.variation.after_acting()
        w.sync_carried_prey()
        self.environment.update()
        if self.failures is not None:
            self.failures.after_acting()
        if w.dims == 3:
            from .sim3d import handle_collisions_3d
            handle_collisions_3d(w, self.robot)
        else:
            handle_collisions(w, self.robot)
        w.sync_carried_prey()
        for cb in self.callbacks:
            cb.update(self)
        w.time += 1

    def run(self, steps: Optional[int] = None, on_step: Optional[Callable[["Simulator"], None]] = None) -> None:
        n = self.world.steps if steps is None else steps
        for _ in range(n):
            self.step()
            if on_step is not None:
                on_step(self)
