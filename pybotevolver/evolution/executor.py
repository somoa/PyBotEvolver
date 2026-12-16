"""Evaluation of genomes, sequential or spread over CPU cores.

Replaces JBotEvolver's ``SequentialTaskExecutor``/``ParallelTaskExecutor`` (threads) and
the Conillon cluster executor. Every (genome, sample) pair becomes one simulated world;
worlds are packed into a few large batches so that each process advances many worlds
per NumPy call.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Sequence

import numpy as np

from ..config import Args, Config
from ..registry import register, lookup


def evaluate_worlds(config: Config, genomes: np.ndarray, seeds: Sequence[int], sample_index: Sequence[int],
                    noise_seed: int, steps: Optional[int] = None) -> np.ndarray:
    """Simulate one batch of worlds (one per row of ``genomes``) and return their fitness."""
    from ..sim.simulator import Simulator
    from .evaluation import create_evaluation
    sim = Simulator(config, seeds, sample_index, noise_seed=noise_seed, steps=steps)
    if sim.controller.evolvable:
        sim.set_genomes(genomes)
    ev = create_evaluation(sim, config["--evaluation"])
    sim.add_callback(ev)
    sim.run()
    return np.asarray(ev.get_fitness(), dtype=float)


def _worker(payload):
    return evaluate_worlds(*payload)


def _warm_up(config: Config) -> None:
    """Run a one-step simulation so every compiled kernel is loaded in this process."""
    from ..sim.simulator import Simulator
    sim = Simulator(config, [0], steps=1)
    if sim.controller.evolvable:
        sim.set_genomes(np.zeros((1, sim.genome_length)))
    sim.run(1)


class TaskExecutor:
    """Evaluates ``genomes`` (K, G) on ``seeds`` (S,) -> fitness (K, S)."""

    def __init__(self, args: Optional[Args] = None):
        self.args = args or Args()
        self.max_batch = self.args.int("maxbatch", 4096)

    def _make_batches(self, genomes, seeds, n_parts):
        K, S = len(genomes), len(seeds)
        g_idx = np.repeat(np.arange(K), S)
        s_idx = np.tile(np.arange(S), K)
        total = K * S
        n_parts = max(1, min(total, max(n_parts, -(-total // self.max_batch))))
        bounds = np.linspace(0, total, n_parts + 1).astype(int)
        return g_idx, s_idx, [(bounds[i], bounds[i + 1]) for i in range(n_parts) if bounds[i + 1] > bounds[i]]

    def _payloads(self, config, genomes, seeds, noise_seed, steps, n_parts):
        seeds = np.asarray(seeds)
        g_idx, s_idx, parts = self._make_batches(genomes, seeds, n_parts)
        payloads = []
        for k, (a, b) in enumerate(parts):
            payloads.append((config, genomes[g_idx[a:b]], seeds[s_idx[a:b]], s_idx[a:b],
                             int(noise_seed) * 1009 + k, steps))
        return g_idx, s_idx, payloads

    def evaluate(self, config: Config, genomes: np.ndarray, seeds: Sequence[int], noise_seed: int,
                 steps: Optional[int] = None) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


@register("executor")
class SequentialTaskExecutor(TaskExecutor):
    def evaluate(self, config, genomes, seeds, noise_seed, steps=None):
        g_idx, s_idx, payloads = self._payloads(config, genomes, seeds, noise_seed, steps, 1)
        out = np.zeros((len(genomes), len(seeds)))
        flat = np.concatenate([_worker(p) for p in payloads])
        out[g_idx, s_idx] = flat
        return out


@register("executor", "ConillonTaskExecutor")
class ParallelTaskExecutor(TaskExecutor):
    def __init__(self, args=None):
        super().__init__(args)
        self.workers = self.args.int("workers", 0) or os.cpu_count() or 1
        self._pool: Optional[ProcessPoolExecutor] = None

    def _get_pool(self, config) -> ProcessPoolExecutor:
        if self._pool is None:
            method = self.args.str("startmethod") or os.environ.get("PYBOTEVOLVER_START_METHOD") or "fork"
            if method not in mp.get_all_start_methods():
                method = None
            if method == "fork":
                # load/compile the kernels once in the parent so forked workers inherit them
                _warm_up(config)
            ctx = mp.get_context(method) if method else None
            self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=ctx)
        return self._pool

    def evaluate(self, config, genomes, seeds, noise_seed, steps=None):
        g_idx, s_idx, payloads = self._payloads(config, genomes, seeds, noise_seed, steps, self.workers)
        if len(payloads) == 1 or self.workers == 1:
            results = [_worker(p) for p in payloads]
        else:
            results = list(self._get_pool(config).map(_worker, payloads))
        out = np.zeros((len(genomes), len(seeds)))
        out[g_idx, s_idx] = np.concatenate(results)
        return out

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


def create_executor(args: Optional[Args]) -> TaskExecutor:
    if args is None:
        return ParallelTaskExecutor(Args())
    return lookup("executor", args.classname() or "ParallelTaskExecutor")(args)
