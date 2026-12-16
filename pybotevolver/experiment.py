"""High level helpers: evolve, load the best individual, replay and post-evaluate."""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np

from .config import Config, load_config
from .registry import _ensure_loaded


def evolve(config: Config, quiet: bool = False, executor=None):
    """Run the evolution described by ``config`` and return the final population."""
    _ensure_loaded()
    from .evolution.evolution import create_evolution
    evo = create_evolution(config, executor=executor, quiet=quiet)
    return evo.run()


def best_genome(config: Config, generation: Optional[int] = None) -> Optional[np.ndarray]:
    """Best genome of the population referenced by ``--population load=...`` or found in
    the ``--output`` folder (latest generation, or ``generation``)."""
    _ensure_loaded()
    from .evolution.population import Population
    from .evolution.storage import latest_population, resolve_population_path
    pop_args = config.get("--population")
    path = None
    if generation is None and pop_args is not None and "load" in pop_args:
        path = resolve_population_path(pop_args.str("load"), config.source)
    else:
        folder = config.value("--output")
        if folder and config.source and not os.path.isdir(folder):
            alt = os.path.join(os.path.dirname(os.path.abspath(config.source)), "..", folder)
            folder = alt if os.path.isdir(alt) else os.path.dirname(os.path.abspath(config.source))
        if folder:
            if generation is not None:
                path = os.path.join(folder, "populations", f"population{generation}.npz")
            else:
                path = latest_population(folder)
    if path is None or not os.path.exists(path):
        return None
    pop = Population.load(path)
    if pop.best_genome is not None:
        return pop.best_genome
    return pop.genomes[0]


def make_simulator(config: Config, seeds: Sequence[int] = None, genome: Optional[np.ndarray] = None,
                   steps: Optional[int] = None, noise_seed: Optional[int] = None, sample_index=None):
    _ensure_loaded()
    from .sim.simulator import Simulator
    if seeds is None:
        seeds = [config.random_seed]
    sim = Simulator(config, seeds, sample_index=sample_index, noise_seed=noise_seed, steps=steps)
    if genome is not None and sim.controller.evolvable:
        sim.set_genomes(np.asarray(genome))
    return sim


def post_evaluate(config: Config, genome: np.ndarray, samples: int = 100, seed: int = 0,
                  workers: int = 0) -> np.ndarray:
    """Evaluate one genome on ``samples`` fresh environments; returns one fitness per sample."""
    _ensure_loaded()
    from .config import Args
    from .evolution.executor import ParallelTaskExecutor
    ex = ParallelTaskExecutor(Args(f"workers={workers}") if workers else Args())
    seeds = np.random.default_rng(seed).integers(0, 2 ** 62, size=samples)
    try:
        return ex.evaluate(config, np.asarray(genome)[None, :], seeds, noise_seed=seed)[0]
    finally:
        ex.close()


def load(path: str, extra: Optional[str] = None) -> Config:
    return load_config(path, extra)
