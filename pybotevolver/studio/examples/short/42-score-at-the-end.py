# title: A score for the whole swarm
# about: A class that looks at all robots together: nobody is left behind.
# group: extend
# start: {"task": "light", "world": {"robots": 6}, "training": {"population": 40, "generations": 20, "samples": 2}}
# needs: evolution, light, wheels, !fly

# %% [markdown]
# ## A score for the whole swarm
# Some goals belong to the swarm and not to one robot. A class can look at all robots together: `get_fitness` returns one number for each world, and
# its value at the end of the trial counts. `@register` gives the class a name, and the experiment asks for it by that name.
# Here only the **last** robot counts, the one that is farthest from the light.

# %%
import numpy as np
from pybotevolver.evolution.evaluation import EvaluationFunction
from pybotevolver.registry import register
from pybotevolver.studio import train, with_fitness


@register("evaluation")
class NobodyLeftBehind(EvaluationFunction):
    """1 when every robot is at the light at the end, less for the distance of the last one."""

    def get_fitness(self):
        world = self.simulator.world
        to_light = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)      # (worlds, robots)
        return 1 - to_light.max(axis=1) / world.width                                     # one number for each world


together = with_fitness(experiment, "NobodyLeftBehind")
all_of_them = train(together)

# %% [markdown]
# **Change it**
# - Count the average robot instead: `mean` for `max`. Which one learns faster, and why?
# - To add something up on the way, write `update(self, simulator)`. It runs after every step and can add to `self.fitness`.

