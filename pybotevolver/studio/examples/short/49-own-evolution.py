# title: Your own way to evolve
# about: How the next generation is made from the scores of this one.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 20, "samples": 2}}
# needs: evolution

# %% [markdown]
# ## Your own way to evolve
# `self.genomes` has one row for each network and `self.fitness` has their scores. The only thing to write is `create_next_generation`.
# This one holds **tournaments**: draw three at random, and the best of them becomes a parent.

# %%
import numpy as np
from pybotevolver.evolution.population import Population
from pybotevolver.registry import register
from pybotevolver.studio import curves, train


@register("population")
class TournamentEvolution(Population):
    def create_next_generation(self):
        rng = np.random.default_rng(self.generation_seed)            # so that a run can be repeated
        rivals = rng.integers(0, len(self.genomes), size=(self.size - 1, 3))
        winners = rivals[np.arange(len(rivals)), self.fitness[rivals].argmax(axis=1)]
        children = self.mutate(self.genomes[winners], len(winners), rng)
        best = self.genomes[self.fitness.argmax()]                   # the best one stays as it is
        self._next(np.vstack([best, children]), rng)


tournament = experiment.copy()
tournament["--population"].set("classname", "TournamentEvolution")
curves({"tournaments": train(tournament, live=False), "as it was": train(experiment, live=False)})

# %% [markdown]
# **Change it**
# - Draw 2 or 10 rivals. What happens to the variety of the population?
# - Mix two parents: for every weight, take it from one or the other.

