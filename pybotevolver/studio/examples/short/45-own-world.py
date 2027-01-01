# title: Your own world
# about: Where things are at the start, and what happens in every step.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: light, wheels, evolution, !fly

# %% [markdown]
# ## Your own world
# An environment has three parts. `__init__` reads the settings, `setup` puts everything in its place, and `update` runs after every step.
# In this one the light **walks round in a circle**, and the robots have to follow it.

# %%
import numpy as np
from pybotevolver.registry import register
from pybotevolver.sim.environments import Environment
from pybotevolver.studio import train, watch, with_fitness


@register("environment")
class CirclingLight(Environment):
    def __init__(self, world, args):
        super().__init__(world, args)                       # width, height, steps, walls
        self.radius = args.float("radius", 1.2)             # a setting of your own, and its usual value

    def setup(self):
        super().setup()
        w = self.world
        u = w.per_world_uniform(1 + w.num_robots * 3)                # random numbers from the seed: the same seed, the same layout
        self.start = u[:, 0] * 2 * np.pi
        w.add_lights(self.light_now()[:, None], 0.1)        # one light in every world
        robots = u[:, 1:].reshape(w.num_envs, w.num_robots, 3)
        self.place_robots((robots[..., :2] - 0.5) * [w.width - 0.6, w.height - 0.6], robots[..., 2] * 2 * np.pi)

    def light_now(self):
        angle = self.start + 0.1 * self.world.time * self.world.dt          # 0.1 radians per second
        return self.radius * np.stack([np.cos(angle), np.sin(angle)], -1)

    def update(self):
        self.world.light_pos[:, 0] = self.light_now()


circling = experiment.copy()
circling["--environment"] = "classname=CirclingLight, radius=1.2, arena=1, width=4, height=4, steps=400"


def near_the_light(world):
    return 1 - np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1) / world.width


circling = with_fitness(circling, near_the_light)          # the usual score is for a light that stands still
watch(circling)

# %%
followers = train(circling)

# %% [markdown]
# **Change it**
# - Let the light turn round when a robot reaches it.
# - Count something: `self.found = self.counter("found")` in `setup`, then `self.found += ...` in `update`. A score can read `world.stats["found"]`.

