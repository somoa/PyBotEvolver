"""Populations / evolutionary algorithms (ports of ``evolutionaryrobotics.populations``)."""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import Args
from ..registry import register, lookup

GENE_MIN, GENE_MAX = -10.0, 10.0


class Population:
    """Base class. Genomes are kept as a (size, genome_length) array."""

    #: True for algorithms that need the behaviour of every genome (a ``--behaviour`` section)
    uses_behaviour = False

    def __init__(self, args: Args, genome_length: int):
        self.args = args
        self.genome_length = int(genome_length)
        self.size = args.int("size", 100)
        self.generations = args.int("generations", 100)
        self.samples = args.int("samples", 5)
        self.mutation_rate = args.float("mutationrate", 0.1)
        self.generation = 0
        self.generation_seed = 0
        self.genomes = np.zeros((0, self.genome_length))
        self.fitness = np.full(0, np.nan)
        # how each genome behaved, (size, values), when the experiment has a --behaviour section
        self.behaviours = np.zeros((0, 0))
        self.behaviour_names: List[str] = []
        self.best_genome: Optional[np.ndarray] = None
        self.best_fitness = -np.inf
        # increasing samples / steps
        self.inc_samples = None
        if "increasesamplesperindividual" in args:
            self.inc_samples = (args.int("startsamples"), args.int("endsamples"), args.float("samplespergeneration"))
        self.inc_steps = None
        if "increasestepsperrun" in args:
            self.inc_steps = (args.int("startsteps"), args.int("endsteps"), args.float("stepspergeneration"))
        # fitness threshold
        self.threshold = None
        self.above_threshold = 0
        self.threshold_reached = False
        if "enablefitnessthreshold" in args:
            self.threshold = (args.float("fitnessthreshold"), args.int("numberofgenerationsabovefitnessthresholdrequired"))

    def prepare(self, controller) -> None:
        """Called once before evolving, for algorithms that need to know what the genes are."""

    # ------------------------------------------------------------------ schedule
    def samples_per_chromosome(self) -> int:
        if self.inc_samples is None:
            return self.samples
        start, end, per_gen = self.inc_samples
        return int(min(start + self.generation * per_gen, end))

    def steps_per_sample(self, default: int) -> int:
        if self.inc_steps is None:
            return default
        start, end, per_gen = self.inc_steps
        return int(min(start + self.generation * per_gen, end))

    def sample_seeds(self) -> np.ndarray:
        """Environment seeds for this generation (shared by all individuals)."""
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        return rng.integers(0, 2 ** 62, size=self.samples_per_chromosome())

    # ------------------------------------------------------------------ evaluation
    @property
    def evaluated(self) -> bool:
        return len(self.fitness) == len(self.genomes) and len(self.fitness) > 0 and not np.any(np.isnan(self.fitness))

    def set_fitness(self, fitness: np.ndarray) -> None:
        self.fitness = np.asarray(fitness, dtype=float).copy()
        i = int(np.argmax(self.fitness))
        self.best_genome = self.genomes[i].copy()
        self.best_fitness = float(self.fitness[i])

    @property
    def highest(self) -> float:
        return float(np.max(self.fitness))

    @property
    def average(self) -> float:
        return float(np.mean(self.fitness))

    @property
    def lowest(self) -> float:
        return float(np.min(self.fitness))

    def top(self, k: int) -> np.ndarray:
        order = np.argsort(-self.fitness, kind="stable")
        return self.genomes[order[:k]]

    def check_threshold(self) -> bool:
        if self.threshold is None:
            return False
        if self.highest >= self.threshold[0]:
            self.above_threshold += 1
        else:
            self.above_threshold = 0
        return self.above_threshold >= self.threshold[1]

    def evolution_done(self) -> bool:
        return self.generation >= self.generations or self.threshold_reached

    def describe(self) -> str:
        """Anything worth adding to the line printed for every generation."""
        return ""

    # ------------------------------------------------------------------ variation
    def create_random_population(self) -> None:
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.genomes = rng.standard_normal((self.size, self.genome_length)) * 2.0
        self.fitness = np.full(self.size, np.nan)
        self.generation_seed = int(rng.integers(0, 2 ** 31))

    def create_next_generation(self) -> None:
        raise NotImplementedError

    def mutate(self, parents: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """``n`` mutated copies of the parents, shared out evenly among them."""
        children = parents[np.arange(n) % len(parents)].copy()
        mask = rng.random(children.shape) < self.mutation_rate
        children[mask] += rng.standard_normal(int(mask.sum()))
        np.clip(children, GENE_MIN, GENE_MAX, out=children)
        return children

    def _next(self, genomes: np.ndarray, rng: np.random.Generator) -> None:
        """Move on to the next generation, with these genomes still to be tested."""
        self.genomes = genomes
        self.fitness = np.full(len(genomes), np.nan)
        self.generation += 1
        self.generation_seed = int(rng.integers(0, 2 ** 31))

    # ------------------------------------------------------------------ persistence
    def state(self) -> Dict[str, Any]:
        return {
            "classname": type(self).__name__,
            "args": self.args.to_string(),
            "genome_length": self.genome_length,
            "generation": self.generation,
            "generation_seed": self.generation_seed,
            "genomes": self.genomes,
            "fitness": self.fitness,
            "best_genome": self.best_genome if self.best_genome is not None else np.zeros(0),
            "best_fitness": self.best_fitness,
            "above_threshold": self.above_threshold,
            "extra": json.dumps(self.extra_state()),
            "behaviours": self.behaviours,
            **self.extra_arrays(),
        }

    def extra_state(self) -> Dict[str, Any]:
        return {}

    def load_extra_state(self, extra: Dict[str, Any]) -> None:
        pass

    def extra_arrays(self) -> Dict[str, np.ndarray]:
        """Like :meth:`extra_state`, for arrays."""
        return {}

    def load_extra_arrays(self, arrays) -> None:
        pass

    def save(self, path: str) -> None:
        np.savez_compressed(path, **{k: np.asarray(v) for k, v in self.state().items()})

    @staticmethod
    def load(path: str, args: Optional[Args] = None) -> "Population":
        d = np.load(path if path.endswith(".npz") else path + ".npz", allow_pickle=False)
        cls = lookup("population", str(d["classname"]))
        stored = Args(str(d["args"]))
        if args is not None:  # command line / conf values (e.g. more generations) override
            for k, v in args.items():
                if k.lower() not in ("load", "showbest", "parentfolder", "genomelength"):
                    stored.set(k, v)
        pop = cls(stored, int(d["genome_length"]))
        pop.generation = int(d["generation"])
        pop.generation_seed = int(d["generation_seed"])
        pop.genomes = d["genomes"]
        pop.fitness = d["fitness"]
        bg = d["best_genome"]
        pop.best_genome = bg if bg.size else None
        pop.best_fitness = float(d["best_fitness"])
        pop.above_threshold = int(d["above_threshold"])
        if "behaviours" in d.files:  # not in files from older versions
            pop.behaviours = d["behaviours"]
        pop.load_extra_state(json.loads(str(d["extra"])))
        pop.load_extra_arrays(d)
        return pop


@register("population")
class MuLambdaPopulation(Population):
    """(mu, lambda) evolution with elitism: the best ``lambda`` individuals are parents,
    the best ``elites`` are copied unchanged, the rest are mutated copies of the parents
    (gaussian mutation, rate ``mutationrate``, genes clamped to [-10, 10])."""

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        self.elites = args.int("elites", 5)
        self.lambda_ = args.int("lambda", args.int("mu", 5))
        self.fixed_initial = args.bool("fixedinitialpopulation")
        self.initial_weights = args.floats("initialweights")
        if self.lambda_ >= self.size:
            raise ValueError(f"There are {self.size} individuals in the population and lambda is {self.lambda_}")
        if self.elites >= self.size:
            raise ValueError(f"There are {self.size} individuals in the population and the elite is {self.elites}")

    def create_random_population(self) -> None:
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        if self.fixed_initial and self.initial_weights:
            self.genomes = np.tile(np.asarray(self.initial_weights), (self.size, 1))
        else:
            self.genomes = rng.standard_normal((self.size, self.genome_length)) * 2.0
        self.fitness = np.full(self.size, np.nan)
        self.generation_seed = int(rng.integers(0, 2 ** 31))

    def create_next_generation(self) -> None:
        if not self.evaluated:
            raise RuntimeError("Trying to create a new generation before all individuals have been evaluated")
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        order = np.argsort(-self.fitness, kind="stable")
        parents = self.genomes[order[:self.lambda_]]
        elites = self.genomes[order[:self.elites]].copy()
        children = self.mutate(parents, self.size - self.elites, rng)
        self._next(np.concatenate([elites, children]), rng)


@register("population")
class MuPlusLambdaPopulation(MuLambdaPopulation):
    """(mu + lambda): the ``mu`` best survive and each produces ``size/mu - 1`` offspring."""

    def __init__(self, args, genome_length):
        args = args.copy()
        if "elites" not in args:
            args.set("elites", args.int("mu", args.int("lambda", 5)))
        super().__init__(args, genome_length)
        self.elites = self.lambda_


@register("population")
class SimpleGAPopulation(Population):
    """Generational GA with tournament selection, uniform crossover and gaussian mutation."""

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        self.elites = args.int("elites", 1)
        self.tournament = args.int("tournament", 3)
        self.crossover = args.float("crossoverrate", 0.5)
        self.sigma = args.float("mutationsigma", 1.0)

    def create_next_generation(self):
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        n = self.size - self.elites
        idx = rng.integers(0, self.size, size=(2, n, self.tournament))
        winners = np.take_along_axis(idx, np.argmax(self.fitness[idx], axis=-1)[..., None], -1)[..., 0]
        a, b = self.genomes[winners[0]], self.genomes[winners[1]]
        cross = (rng.random((n, 1)) < self.crossover) & (rng.random(a.shape) < 0.5)
        children = np.where(cross, b, a)
        mask = rng.random(children.shape) < self.mutation_rate
        children = children + mask * rng.standard_normal(children.shape) * self.sigma
        np.clip(children, GENE_MIN, GENE_MAX, out=children)
        self._next(np.concatenate([self.top(self.elites), children]), rng)


def create_population(args: Args, genome_length: int) -> Population:
    return lookup("population", args.classname() or "MuLambdaPopulation")(args, genome_length)
