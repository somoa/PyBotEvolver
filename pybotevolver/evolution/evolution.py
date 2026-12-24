"""Evolution drivers (port of ``evolutionaryrobotics.evolution.GenerationalEvolution``)."""
from __future__ import annotations

import sys
import time
from typing import Callable, Optional

import numpy as np

from ..config import Args, Config
from ..registry import register, lookup
from .behaviour import behaviour_args, behaviour_names
from .executor import TaskExecutor, create_executor
from .population import Population, create_population
from .storage import DiskStorage, resolve_population_path


def _controller(config: Config):
    from ..sim.simulator import Simulator
    return Simulator(config, [config.random_seed], steps=1).controller


def genome_length(config: Config) -> int:
    return _controller(config).genome_length


class Evolution:
    def __init__(self, config: Config, executor: Optional[TaskExecutor] = None, args: Optional[Args] = None,
                 quiet: bool = False):
        self.config = config
        self.args = args or config.get("--evolution") or Args()
        self.executor = executor or create_executor(config.get("--executor"))
        self.quiet = quiet or self.args.bool("supressmessages")
        self._stop = False

    def stop(self) -> None:
        self._stop = True

    def run(self):
        raise NotImplementedError


@register("evolution", "SingleSampleGenerationalEvolution")
class GenerationalEvolution(Evolution):
    def __init__(self, config, executor=None, args=None, quiet=False):
        super().__init__(config, executor, args, quiet)
        pop_args = config.get("--population") or Args("classname=MuLambdaPopulation")
        controller = _controller(config)
        self.genome_length = controller.genome_length
        pop_args.set("genomelength", self.genome_length)
        self.resumed = False
        if "load" in pop_args:
            path = resolve_population_path(pop_args.str("load"), config.source)
            self.population: Population = Population.load(path, pop_args)
            self.resumed = True
        else:
            self.population = create_population(pop_args, self.genome_length)
            self.population.generation_seed = config.random_seed
        self.population.prepare(controller)
        self.uses_behaviour = behaviour_args(config) is not None
        if self.uses_behaviour:
            self.population.behaviour_names = behaviour_names(config)
        elif self.population.uses_behaviour:
            raise ValueError(f"{type(self.population).__name__} needs to know what makes two behaviours different. Add a "
                             "section such as: --behaviour classname=SwarmBehaviour, features=speed;spread")
        output = config.value("--output")
        self.storage = DiskStorage(output, config) if output else None
        self.env_steps = config["--environment"].int("steps", 100)

    def log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, flush=True)

    def evaluate_population(self) -> None:
        pop = self.population
        seeds = pop.sample_seeds()
        steps = pop.steps_per_sample(self.env_steps)
        run = dict(noise_seed=pop.generation_seed, steps=steps)
        if self.uses_behaviour:
            fit, how = self.executor.evaluate(self.config, pop.genomes, seeds, behaviour=True, **run)
            pop.behaviours = how.mean(axis=1)
        else:
            fit = self.executor.evaluate(self.config, pop.genomes, seeds, **run)
        pop.set_fitness(fit.mean(axis=1))

    def run(self, on_generation: Optional[Callable[[Population], None]] = None) -> Population:
        pop = self.population
        if self.storage:
            self.storage.start(resume=self.resumed)
        if not self.resumed:
            pop.create_random_population()
        elif pop.evaluated:
            pop.create_next_generation()
        try:
            while not pop.evolution_done() and not self._stop:
                t0 = time.time()
                self.evaluate_population()
                note = pop.describe() and pop.describe() + "\t"
                self.log(f"Generation {pop.generation}\tHighest: {pop.highest:.4f}\tAverage: {pop.average:.4f}"
                         f"\tLowest: {pop.lowest:.4f}\t{note}({time.time() - t0:.2f}s)")
                if self.storage:
                    self.storage.save_population(pop)
                if on_generation:
                    on_generation(pop)
                if pop.generation + 1 >= pop.generations:
                    pop.generation += 1  # mark as finished, keep the evaluated genomes
                    break
                pop.create_next_generation()
        finally:
            self.executor.close()
        return pop


def create_evolution(config: Config, **kw) -> Evolution:
    args = config.get("--evolution") or Args("classname=GenerationalEvolution")
    return lookup("evolution", args.classname() or "GenerationalEvolution")(config, args=args, **kw)
