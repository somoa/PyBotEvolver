"""High level helpers: evolve, load the best individual, replay and post-evaluate."""
from __future__ import annotations

import os
from typing import Dict, Optional, Sequence

import numpy as np

from .config import Args, Config, load_config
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
    from .evolution.population import Population
    path = _population_path(config, generation)
    if path is None:
        return None
    pop = Population.load(path)
    if pop.best_genome is not None:
        return pop.best_genome
    return pop.genomes[0]


def behaviour_map(config: Config, generation: Optional[int] = None, bins=None):
    """The :class:`~pybotevolver.evolution.diversity.BehaviourMap` of a saved run that has a
    ``--behaviour`` section: the best controller found for each kind of behaviour.

    A MAP-Elites run keeps this map itself. For other algorithms it is put together from every genome
    tested up to ``generation`` (default: the last), with ``bins`` parts per behaviour value (10).
    Those scores come from different samples, so they favour lucky genomes a little."""
    from .evolution.behaviour import behaviour_args, behaviour_names
    path = _population_path(config, generation)
    if path is None:
        raise FileNotFoundError("No evolved population found")
    return map_from_file(path, bins, behaviour_names(config) if behaviour_args(config) is not None else None)


def map_from_file(path: str, bins=None, names=None):
    """:func:`behaviour_map` of the run that saved the population file ``path``, up to that file."""
    from .evolution.diversity import BehaviourMap, parse_bins
    from .evolution.population import Population
    from .evolution.storage import population_files
    pop = Population.load(path)
    if getattr(pop, "map", None) is not None:
        if bins is not None:
            raise ValueError("The bins of a MAP-Elites run are fixed; bins is for other algorithms")
        return pop.map
    if not pop.behaviours.size:
        raise ValueError("This run did not record behaviours. Add a --behaviour section and evolve again")
    dims = pop.behaviours.shape[1]
    if bins is not None and not isinstance(bins, (int, str)):
        bins = ";".join(str(b) for b in bins)
    out = BehaviourMap(parse_bins(None if bins is None else str(bins), dims), pop.genome_length, names)
    for g, f in population_files(os.path.dirname(path)):
        if g <= pop.generation:
            p = Population.load(f)
            if p.behaviours.shape[1:] == (dims,):
                out.add(p.genomes, p.fitness, p.behaviours)
    return out


def evolved_networks(config: Config, genome: Optional[np.ndarray] = None):
    """The neurons and connections of a genome evolved with NEAT (default: the best one), as a list
    with one :class:`~pybotevolver.controllers.graph.NetworkGraph` for each evolved controller. Draw
    one with its ``plot()``."""
    from .controllers.graph import network_graphs
    if genome is None:
        genome = best_genome(config)
        if genome is None:
            raise FileNotFoundError("No evolved population found")
    return network_graphs(make_simulator(config, steps=1).controller, np.asarray(genome))


def _population_path(config: Config, generation: Optional[int]) -> Optional[str]:
    """File of the generation to load, or None if there is none."""
    _ensure_loaded()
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
    return path if path is not None and os.path.exists(path) else None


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
    from .evolution.executor import ParallelTaskExecutor
    ex = ParallelTaskExecutor(Args(f"workers={workers}") if workers else Args())
    seeds = np.random.default_rng(seed).integers(0, 2 ** 62, size=samples)
    try:
        return ex.evaluate(config, np.asarray(genome)[None, :], seeds, noise_seed=seed)[0]
    finally:
        ex.close()


def with_failures(config: Config, **settings) -> Config:
    """A copy of ``config`` with these ``--failures`` settings, such as ``robots=2`` or
    ``sensors="40%"``. Settings that are not given stay as they were."""
    cfg = config.copy()
    args = cfg.get("--failures") or Args()
    for k, v in settings.items():
        args.set(k, v)
    cfg["--failures"] = args
    return cfg


def failure_test(config: Config, genome: np.ndarray, counts: Optional[Sequence[int]] = None, samples: int = 100,
                 seed: int = 0, workers: int = 0) -> Dict[str, Dict[int, np.ndarray]]:
    """How the fitness falls as more robots fail. Returns ``{"robots": {0: scores, 1: scores...},
    "sensors": {...}}``: the scores of the same ``samples`` trials when that many robots break down,
    and when that many lose their sensors. ``counts`` defaults to none up to all of them.

    The other settings of a ``--failures`` section (``start``, ``end``, ``among``, ``sensorids``) apply."""
    _ensure_loaded()
    from .evolution.executor import ParallelTaskExecutor
    if counts is None:
        n = make_simulator(config, steps=1).world.N
        counts = np.unique(np.rint(np.linspace(0, n, min(n, 10) + 1)).astype(int)).tolist()
    seeds = np.random.default_rng(seed).integers(0, 2 ** 62, size=samples)
    ex = ParallelTaskExecutor(Args(f"workers={workers}") if workers else Args())

    def scores(robots, sensors):
        cfg = with_failures(config, robots=robots, sensors=sensors)
        return ex.evaluate(cfg, np.asarray(genome)[None, :], seeds, noise_seed=seed)[0]
    try:
        none = scores(0, 0) if 0 in counts else None
        return {"robots": {k: scores(k, 0) if k else none for k in counts},
                "sensors": {k: scores(0, k) if k else none for k in counts}}
    finally:
        ex.close()


def plot_failures(results: Dict[str, Dict[int, np.ndarray]], ax=None):
    """Draw the result of :func:`failure_test`: average fitness and its standard error. Returns the axes."""
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.subplots(figsize=(6.5, 4))[1]
    for key, label, colour, marker in (("robots", "robots stop", "#257de0", "o"),
                                       ("sensors", "robots lose their sensors", "#f47230", "s")):
        r = results[key]
        ax.errorbar(list(r), [f.mean() for f in r.values()], [f.std() / len(f) ** 0.5 for f in r.values()],
                    color=colour, marker=marker, ms=7, lw=2, capsize=3, label=label)
    ax.set_xlabel("robots that fail")
    ax.set_ylabel("average fitness")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
    ax.grid(axis="y", color="#e5e4df")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    return ax


def load(path: str, extra: Optional[str] = None) -> Config:
    return load_config(path, extra)
