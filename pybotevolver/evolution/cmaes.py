"""CMA-ES: evolution that learns in which directions, and how far, to mutate."""
from __future__ import annotations

import numpy as np

from ..registry import register
from .population import GENE_MAX, GENE_MIN, Population


@register("population", "CMAES", "CMA-ES")
class CMAESPopulation(Population):
    """Covariance matrix adaptation evolution strategy, (mu/mu_w, lambda) (Hansen, 2016).

    There are no parents. Each generation draws genomes from a normal distribution, and moves its centre
    towards the best ``mu`` of them. The first genome of a generation is the centre itself: late in a run
    it is often better than any of the others, but it takes no part in the learning. The step size ``sigma`` grows while the centre keeps
    moving the same way and shrinks when it goes back and forth, and the covariance matrix learns which
    genes should change together. ``separable`` learns one step per gene instead of the whole matrix,
    for genomes of thousands of genes.

    It works best with small populations and many generations. Without ``size``, it uses 5 + 3 ln(genes).
    Genes outside [-10, 10] are tested at the limit. The first generation is as random as that of the
    other algorithms: centre 0 and standard deviation 2."""

    def __init__(self, args, genome_length):
        super().__init__(args, genome_length)
        n = self.genome_length
        if "size" not in args:
            self.size = 5 + int(3 * np.log(max(n, 1)))
        size = self.size - 1                     # without the centre
        self.sigma = args.float("sigma", 2.0)
        self.separable = args.bool("separable")
        self.mu = args.int("mu", size // 2)
        if size < 4:
            raise ValueError("CMA-ES needs a population of at least 5")
        if not 1 <= self.mu <= size // 2:
            raise ValueError(f"mu must be between 1 and {size // 2}, half of the population")
        if self.sigma <= 0:
            raise ValueError("sigma must be positive")
        w = np.log((size + 1) / 2) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / w.sum()
        m = self.mu_eff = 1 / (self.weights ** 2).sum()
        # learning rates, from the reference above
        self.c_sigma = (m + 2) / (n + m + 5)
        self.damping = 1 + 2 * max(0.0, np.sqrt((m - 1) / (n + 1)) - 1) + self.c_sigma
        self.c_c = (4 + m / n) / (n + 4 + 2 * m / n)
        self.c_1 = 2 / ((n + 1.3) ** 2 + m)
        self.c_mu = 2 * (m - 2 + 1 / m) / ((n + 2) ** 2 + m)
        if self.separable:                       # far fewer numbers to learn, so faster (Ros and Hansen, 2008)
            self.c_1, self.c_mu = self.c_1 * (n + 2) / 3, self.c_mu * (n + 2) / 3
        self.c_1 = min(self.c_1, 1.0)
        self.c_mu = min(1 - self.c_1, self.c_mu)
        self.expected = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))      # length of a random vector
        self.mean = np.zeros(n)
        self.covariance = np.ones(n) if self.separable else np.eye(n)
        self.path_sigma, self.path_c = np.zeros(n), np.zeros(n)
        self.moves = np.zeros((0, n))            # how far each genome was drawn from the mean, in sigmas

    def _axes(self):
        """(directions, their standard deviations) of the covariance matrix."""
        if self.separable:
            return None, np.sqrt(self.covariance)
        values, vectors = np.linalg.eigh(self.covariance)
        return vectors, np.sqrt(np.maximum(values, 1e-20))

    def _draw(self, rng: np.random.Generator) -> np.ndarray:
        axes, sd = self._axes()
        z = rng.standard_normal((self.size, self.genome_length)) * sd
        z[0] = 0                                 # the centre
        self.moves = z if axes is None else z @ axes.T
        return np.clip(self.mean + self.sigma * self.moves, GENE_MIN, GENE_MAX)

    def create_random_population(self):
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.genomes = self._draw(rng)
        self.fitness = np.full(self.size, np.nan)
        self.generation_seed = int(rng.integers(0, 2 ** 31))

    def _learn(self) -> None:
        """Move and reshape the distribution towards the best genomes."""
        best = self.moves[1:][np.argsort(-self.fitness[1:], kind="stable")[:self.mu]]
        step = self.weights @ best
        axes, sd = self._axes()
        self.mean = np.clip(self.mean + self.sigma * step, GENE_MIN, GENE_MAX)
        whitened = step / sd if axes is None else axes @ ((axes.T @ step) / sd)
        c = self.c_sigma
        self.path_sigma = (1 - c) * self.path_sigma + np.sqrt(c * (2 - c) * self.mu_eff) * whitened
        length = np.linalg.norm(self.path_sigma)
        # hold the other path still while sigma grows fast, or the matrix would grow too
        steady = length / np.sqrt(1 - (1 - c) ** (2 * (self.generation + 1))) < (1.4 + 2 / (self.genome_length + 1)) * self.expected
        c = self.c_c
        self.path_c = (1 - c) * self.path_c + steady * np.sqrt(c * (2 - c) * self.mu_eff) * step
        keep = 1 - self.c_1 - self.c_mu + (0 if steady else self.c_1 * c * (2 - c))
        if self.separable:
            self.covariance = (keep * self.covariance + self.c_1 * self.path_c ** 2 + self.c_mu * (self.weights @ best ** 2))
        else:
            self.covariance = (keep * self.covariance + self.c_1 * np.outer(self.path_c, self.path_c)
                               + self.c_mu * (best.T * self.weights) @ best)
            self.covariance = (self.covariance + self.covariance.T) / 2
        self.sigma *= float(np.exp(min(1.0, (self.c_sigma / self.damping) * (length / self.expected - 1))))
        # beyond this, every genome would be at the limits
        self.sigma = min(self.sigma, GENE_MAX / np.sqrt(np.max(self.covariance if self.separable else np.diag(self.covariance))))

    def create_next_generation(self):
        if not self.evaluated:
            raise RuntimeError("Trying to create a new generation before all individuals have been evaluated")
        rng = np.random.default_rng(self.generation_seed & 0xFFFFFFFFFFFFFFFF)
        self.threshold_reached = self.check_threshold()
        self._learn()
        self._next(self._draw(rng), rng)

    def describe(self):
        return f"Step: {self.sigma:.3f}"

    def extra_state(self):
        return dict(sigma=self.sigma)

    def load_extra_state(self, extra):
        self.sigma = extra["sigma"]

    def extra_arrays(self):
        c = self.covariance if self.separable else self.covariance[np.tril_indices(self.genome_length)]
        return dict(mean=self.mean, covariance=c, path_sigma=self.path_sigma, path_c=self.path_c, moves=self.moves)

    def load_extra_arrays(self, d):
        self.mean, self.path_sigma, self.path_c, self.moves = d["mean"], d["path_sigma"], d["path_c"], d["moves"]
        if self.separable:
            self.covariance = d["covariance"]
        else:
            low = np.zeros((self.genome_length, self.genome_length))
            low[np.tril_indices(self.genome_length)] = d["covariance"]
            self.covariance = low + np.tril(low, -1).T
