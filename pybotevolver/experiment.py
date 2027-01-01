"""High level helpers: load the best controller, simulate and evaluate it."""
from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from .config import Args, Config
from .registry import _ensure_loaded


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


def make_simulator(config: Config, seed: Union[int, Sequence[int], None] = None, genome: Optional[np.ndarray] = None,
                   num_envs: Optional[int] = None, steps: Optional[int] = None):
    """A :class:`~pybotevolver.sim.simulator.Simulator` of ``num_envs`` worlds side by side (default: one).

    ``seed`` picks the layouts: one number for all the worlds together, or a list with one for each of them.
    ``genome`` is the controller, for every world (genes,) or one each (num_envs, genes)."""
    _ensure_loaded()
    from .sim.simulator import Simulator, world_seeds
    seed = config.random_seed if seed is None else seed
    sim = Simulator(config, world_seeds(seed, num_envs), noise_seed=seed if np.ndim(seed) == 0 else None, steps=steps)
    if genome is not None and sim.controller.evolvable:
        sim.set_genomes(np.asarray(genome))
    return sim


def evaluate(config: Config, genome: Optional[np.ndarray] = None, episodes: int = 100, seed: int = 0,
             workers: int = 0) -> np.ndarray:
    """Test a controller in ``episodes`` new trials. Returns the fitness of each.

    Without a ``genome`` it is the best one of a saved evolution, or the trained policies of the experiment."""
    genome, workers = _controller(config, genome, workers)
    return _scores([config], genome, episodes, seed, workers)[0]


def _controller(config: Config, genome: Optional[np.ndarray], workers: int):
    """(genome, worker processes) to test ``config`` with."""
    evolvable = genome is None and make_simulator(config, steps=1).controller.evolvable
    if evolvable:
        genome = best_genome(config)
        if genome is None:
            weights = config["--controllers"].floats("weights") if "--controllers" in config else None
            if weights is None:
                raise ValueError("This experiment has no trained controller. Train it first, or pass a genome")
            genome = np.asarray(weights)
    if genome is None or not np.size(genome):       # trained policies: PyTorch does not like to be forked
        return np.zeros(0), workers or 1
    return np.asarray(genome), workers


def _scores(configs: Iterable[Config], genome: np.ndarray, episodes: int, seed: int, workers: int) -> List[np.ndarray]:
    """Fitness of ``genome`` in the same trials of every experiment in ``configs``."""
    _ensure_loaded()
    from .evolution.executor import ParallelTaskExecutor
    ex = ParallelTaskExecutor(Args(f"workers={workers}") if workers else Args())
    seeds = np.random.default_rng(seed).integers(0, 2 ** 62, size=int(episodes))
    try:
        return [ex.evaluate(c, genome[None, :], seeds, noise_seed=seed)[0] for c in configs]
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


def failure_test(config: Config, genome: Optional[np.ndarray] = None, counts: Optional[Sequence[int]] = None,
                 episodes: int = 100, seed: int = 0, workers: int = 0) -> Dict[str, Dict[int, np.ndarray]]:
    """How the fitness falls as more robots fail. Returns ``{"robots": {0: scores, 1: scores...},
    "sensors": {...}}``: the scores of the same ``episodes`` when that many robots break down,
    and when that many lose their sensors. ``counts`` defaults to none up to all of them.

    The other settings of a ``--failures`` section (``start``, ``end``, ``among``, ``sensor_ids``) apply."""
    genome, workers = _controller(config, genome, workers)
    if counts is None:
        n = make_simulator(config, steps=1).world.num_robots
        counts = np.unique(np.rint(np.linspace(0, n, min(n, 10) + 1)).astype(int)).tolist()
    cases = dict.fromkeys([(k, 0) for k in counts] + [(0, k) for k in counts])      # (0, 0) only once
    scores = dict(zip(cases, _scores([with_failures(config, robots=r, sensors=s) for r, s in cases],
                                     genome, episodes, seed, workers)))
    return {"robots": {k: scores[k, 0] for k in counts}, "sensors": {k: scores[0, k] for k in counts}}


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

