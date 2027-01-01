"""Quality diversity: evolution that looks for different behaviours as well as high scores.

:class:`NoveltySearchPopulation` picks parents that behave unlike the others,
:class:`MapElitesPopulation` keeps the best controller of every kind of behaviour, and
:class:`BehaviourMap` is the table of those controllers. All need a ``--behaviour`` section.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..registry import register
from .behaviour import split_list
from .population import Population

MAX_CELLS = 100_000


class BehaviourMap:
    """The best controller found for each combination of behaviour values.

    Every behaviour value, from 0 to 1, is cut into ``bins[d]`` equal parts, which gives a grid of
    cells. ``fitness`` has the shape of the grid, with NaN in the empty cells. A cell is named by
    its position, such as ``(3, 7)``: fourth part of the first value, eighth of the second.
    """

    def __init__(self, bins: Sequence[int], genome_length: int, names: Optional[Sequence[str]] = None):
        self.bins = tuple(int(b) for b in bins)
        if not self.bins or min(self.bins) < 1 or np.prod(self.bins, dtype=float) > MAX_CELLS:
            raise ValueError(f"A behaviour map needs between 1 and {MAX_CELLS} cells, not {'x'.join(map(str, self.bins))}")
        self.names = list(names or [f"behaviour {d + 1}" for d in range(len(self.bins))])
        self.fitness = np.full(self.bins, np.nan)
        self.genomes = np.zeros(self.bins + (int(genome_length),))
        self.behaviours = np.zeros(self.bins + (len(self.bins),))

    def cell_of(self, behaviours: np.ndarray) -> np.ndarray:
        """Cells (K, D) of behaviours (K, D)."""
        b = np.asarray(self.bins)
        return np.clip(np.floor(np.asarray(behaviours) * b).astype(int), 0, b - 1)

    def add(self, genomes: np.ndarray, fitness: np.ndarray, behaviours: np.ndarray) -> int:
        """Offer controllers to the map; each stays if it beats the one in its cell. Returns how
        many cells changed."""
        changed = set()
        for genome, f, b, cell in zip(genomes, fitness, behaviours, map(tuple, self.cell_of(behaviours))):
            if np.isnan(self.fitness[cell]) or f > self.fitness[cell]:
                self.fitness[cell], self.genomes[cell], self.behaviours[cell] = f, genome, b
                changed.add(cell)
        return len(changed)

    def clear(self) -> None:
        self.fitness[:] = np.nan

    @property
    def filled(self) -> np.ndarray:
        return ~np.isnan(self.fitness)

    def cells(self) -> List[Tuple[int, ...]]:
        """The filled cells, best first."""
        found = np.argwhere(self.filled)
        return [tuple(int(x) for x in c) for c in found[np.argsort(-self.fitness[self.filled], kind="stable")]]

    @property
    def coverage(self) -> float:
        """Share of the cells that hold a controller."""
        return float(self.filled.mean())

    @property
    def qd_score(self) -> float:
        """Sum of the fitness in all cells (negative ones count as 0): grows with both the number
        of behaviours found and how good each is."""
        return float(np.maximum(self.fitness[self.filled], 0).sum())

    def genome(self, cell: Sequence[int]) -> np.ndarray:
        cell = tuple(int(c) for c in cell)
        if len(cell) != len(self.bins) or not all(0 <= c < b for c, b in zip(cell, self.bins)):
            raise LookupError(f"{cell} is not a cell of a {'x'.join(map(str, self.bins))} map")
        if np.isnan(self.fitness[cell]):
            raise LookupError(f"Cell {cell} is empty: no controller behaved like that")
        return self.genomes[cell].copy()

    def solutions(self, n: int = 4, within: float = 0.8) -> List[Tuple[int, ...]]:
        """Up to ``n`` cells that are good and unlike each other: the best one, then each time the
        one that behaves least like those already chosen, among the cells whose fitness is at least
        ``within`` of the best."""
        cells = self.cells()
        if not cells:
            return []
        best = self.fitness[cells[0]]
        good = [c for c in cells if self.fitness[c] >= best - (1 - within) * abs(best)]
        b = np.stack([self.behaviours[c] for c in good])
        chosen, d = [0], np.linalg.norm(b - b[0], axis=1)
        while len(chosen) < min(n, len(good)):
            chosen.append(int(np.argmax(d)))
            d = np.minimum(d, np.linalg.norm(b - b[chosen[-1]], axis=1))
            d[chosen] = -1
        return [good[i] for i in chosen]

    def plot(self, ax=None, vmin: Optional[float] = None, vmax: Optional[float] = None, mark: Sequence = ()):
        """Draw the map with Matplotlib: colour is fitness, blank cells are empty. A map with more
        than two values shows the first two, with the best over the others. ``mark`` lists cells to
        number 1, 2, 3... Returns the axes."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.subplots(figsize=(6, 5))[1]
        f = np.where(self.filled, self.fitness, -np.inf)
        f = f.max(tuple(range(2, f.ndim))) if f.ndim > 2 else f.reshape(self.bins[0], -1)
        image = ax.imshow(np.ma.masked_invalid(np.where(np.isfinite(f), f, np.nan)).T, origin="lower", aspect="auto",
                          extent=(0, 1, 0, 1), cmap="Blues", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_facecolor("#f1efe9")
        ax.set_xlabel(self.names[0])
        if len(self.bins) > 1:
            ax.set_ylabel(self.names[1])
        else:
            ax.set_yticks([])
        for k, c in enumerate(mark):
            y = (c[1] + 0.5) / self.bins[1] if len(self.bins) > 1 else 0.5
            ax.text((c[0] + 0.5) / self.bins[0], y, str(k + 1), ha="center", va="center", fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec="black"))
        ax.figure.colorbar(image, ax=ax, label="fitness")
        return ax


def parse_bins(text: Optional[str], dims: int) -> Tuple[int, ...]:
    """``10`` or ``10;5`` -> the number of parts of each behaviour value."""
    bins = [int(x) for x in split_list(text)] or [10]
    if len(bins) not in (1, dims):
        raise ValueError(f"bins needs one number, or one for each of the {dims} behaviour values")
    return tuple(bins * dims if len(bins) == 1 else bins)


@register("population")
class NoveltySearchPopulation(Population):
    """Evolution that rewards behaving differently. The novelty of a genome is its average distance,
    in behaviour, to its ``neighbours`` most similar ones among the population and an archive of
    past behaviours. Parents are chosen by a mix of novelty and fitness, both scaled to 0..1 within
    the generation: ``novelty_weight`` 1 is pure novelty search, 0 plain evolution. The fittest
    genome is always copied unchanged, so good solutions are not lost on the way."""

    uses_behaviour = True

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        self.novelty_weight = args.float("novelty_weight", 0.5)
        self.neighbours = args.int("neighbours", 15)
        self.archive_rate = args.float("archive_rate", 0.05)
        self.archive_size = args.int("archive_size", 2000)
        self.parents = args.int("parents", max(2, self.size // 5))
        self.elites = args.int("elites", 2)
        if not 0 <= self.novelty_weight <= 1:
            raise ValueError("novelty_weight must be between 0 and 1")
        if self.neighbours < 1 or self.parents < 1:
            raise ValueError("neighbours and parents must be at least 1")
        if self.elites + 1 >= self.size:
            raise ValueError(f"There are {self.size} individuals in the population and the elite is {self.elites}")
        self.archive = np.zeros((0, 0))
        self.novelty = np.zeros(0)

    def set_fitness(self, fitness):
        super().set_fitness(fitness)
        b = self.behaviours
        if self.archive.shape[1] != b.shape[1]:
            self.archive = np.zeros((0, b.shape[1]))
        others = np.concatenate([b, self.archive])
        d = np.linalg.norm(b[:, None] - others[None], axis=-1)
        d[np.arange(len(b)), np.arange(len(b))] = np.inf          # not its own neighbour
        k = min(self.neighbours, len(others) - 1)
        self.novelty = np.sort(np.partition(d, k - 1, axis=1)[:, :k], axis=1).mean(1)
        # archiving at random keeps the archive spread like the search itself (Gomes et al., 2015)
        rng = np.random.default_rng([self.generation_seed & 0xFFFFFFFF, 1])
        self.archive = np.concatenate([self.archive, b[rng.random(len(b)) < self.archive_rate]])[-self.archive_size:]

    def scores(self) -> np.ndarray:
        """What selection maximises."""
        def scaled(v):
            span = np.ptp(v)
            return (v - v.min()) / span if span > 0 else np.zeros(len(v))
        return self.novelty_weight * scaled(self.novelty) + (1 - self.novelty_weight) * scaled(self.fitness)

    def create_next_generation(self):
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        order = np.argsort(-self.scores(), kind="stable")
        keep = [int(np.argmax(self.fitness))]
        keep += [int(i) for i in order[:self.elites + 1] if i != keep[0]][:self.elites]
        children = self.mutate(self.genomes[order[:self.parents]], self.size - len(keep), rng)
        self._next(np.concatenate([self.genomes[keep], children]), rng)

    def extra_arrays(self):
        return dict(archive=self.archive, novelty=self.novelty)

    def load_extra_arrays(self, d):
        self.archive, self.novelty = d["archive"], d["novelty"]


@register("population")
class MapElitesPopulation(Population):
    """MAP-Elites: fills a :class:`BehaviourMap` with the best genome of every kind of behaviour.
    Each generation, ``size`` mutated copies of genomes picked at random from the map are tested and
    offered to it.

    Genomes in the map were tested in different generations, so to be comparable they all face the
    same samples. Every ``resample`` generations, and in the last one, the samples change and the
    whole map is tested again instead of making children. This removes genomes that only suited the
    old samples, so the number of filled cells can drop."""

    uses_behaviour = True

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        self.resample = args.int("resample", 10)
        self.map: Optional[BehaviourMap] = None
        self.map_seed: Optional[int] = None
        self.retest = False
        parse_bins(args.str("bins"), max(1, len(split_list(args.str("bins")))))  # complain about bad numbers now

    def create_random_population(self):
        super().create_random_population()
        self.map_seed = self.generation_seed

    def sample_seeds(self):
        rng = np.random.default_rng(self.map_seed)
        return rng.integers(0, 2 ** 62, size=self.episodes_per_genome())

    def set_fitness(self, fitness):
        self.fitness = np.asarray(fitness, dtype=float).copy()
        if self.map is None:
            self.map = self._new_map(self.behaviours.shape[1])
        if self.retest:
            self.map.clear()
        self.map.add(self.genomes, self.fitness, self.behaviours)
        best = self.map.cells()[0]
        self.best_genome, self.best_fitness = self.map.genome(best), float(self.map.fitness[best])

    def _new_map(self, dims: int) -> BehaviourMap:
        return BehaviourMap(parse_bins(self.args.str("bins"), dims), self.genome_length, self.behaviour_names)

    # the log describes the map, not the children of the moment
    @property
    def highest(self):
        return float(np.nanmax(self.map.fitness))

    @property
    def average(self):
        return float(np.nanmean(self.map.fitness))

    @property
    def lowest(self):
        return float(np.nanmin(self.map.fitness))

    def describe(self):
        return f"Map: {int(self.map.filled.sum())} of {self.map.fitness.size} cells" + (", tested again" if self.retest else "")

    def create_next_generation(self):
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        nxt = self.generation + 1
        self.retest = self.resample > 0 and (nxt % self.resample == 0 or nxt == self.generations - 1)
        known = self.map.genomes[self.map.filled]
        if self.retest:
            self.map_seed = int(rng.integers(0, 2 ** 31))
            genomes = known.copy()
        else:
            genomes = self.mutate(known[rng.integers(0, len(known), self.size)], self.size, rng)
        self._next(genomes, rng)

    def extra_state(self):
        return dict(map_seed=self.map_seed, retest=self.retest, bins=self.map.bins, names=self.map.names)

    def load_extra_state(self, extra):
        self.map_seed, self.retest = extra["map_seed"], extra["retest"]
        self.map = BehaviourMap(extra["bins"], self.genome_length, extra["names"])

    def extra_arrays(self):
        on = self.map.filled
        return dict(map_cells=np.argwhere(on), map_fitness=self.map.fitness[on], map_genomes=self.map.genomes[on],
                    map_behaviours=self.map.behaviours[on])

    def load_extra_arrays(self, d):
        at = tuple(d["map_cells"].T)
        self.map.fitness[at], self.map.genomes[at], self.map.behaviours[at] = (
            d["map_fitness"], d["map_genomes"], d["map_behaviours"])
