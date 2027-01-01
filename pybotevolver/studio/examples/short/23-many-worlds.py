# title: Run many worlds at once
# about: 200 trials in one go, and how to compute with their arrays.
# group: simulator
# start: {"task": "light"}
# needs: light, wheels

# %% [markdown]
# ## Run many worlds at once
# Every seed is one world with its own layout, and all of them step together. That is why arrays have the shape (worlds, robots).
# This also makes training fast. Compute with whole arrays, without a loop over the robots.

# %%
import numpy as np
from pybotevolver import make_simulator

many = make_simulator(experiment, seeds=range(200))
print("positions:", many.world.robot_pos.shape, "= worlds, robots, x and y")

to_light = np.linalg.norm(many.world.robot_pos - many.world.light_pos[:, :1], axis=-1)      # (worlds, robots)
print("the robots start", to_light.mean().round(2), "m from the light on average")
print("the nearest robot of each world starts", to_light.min(axis=1).mean().round(2), "m away")      # axis 1: the robots

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.hist(to_light.ravel(), bins=30)
ax.set(xlabel="distance to the light at the start (m)", ylabel="robots")

# %% [markdown]
# **Change it**
# - Draw all start positions with `ax.scatter`. Where do robots never start?
# - Which seed has the robots closest to the light? Look at `np.argmin(to_light.mean(axis=1))`, then watch that layout.

