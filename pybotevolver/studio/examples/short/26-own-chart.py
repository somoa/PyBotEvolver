# title: Draw your own chart of a trial
# about: Take the paths of the robots and compute something from them.
# group: simulator
# start: {"task": "gather"}
# needs: wheels

# %% [markdown]
# ## Draw your own chart of a trial
# `watch(...)` returns the trial. Its `paths` are the positions of all robots at every moment that was recorded: an array (moments, robots, 2).

# %%
import matplotlib.pyplot as plt
import numpy as np
from pybotevolver.studio import watch

trial = watch(experiment)
middle = trial.paths.mean(axis=1, keepdims=True)                        # the middle of the swarm at every moment
size = np.linalg.norm(trial.paths - middle, axis=-1).mean(axis=1)       # how far the robots are from it
seconds = np.linspace(0, trial.recording["seconds"], len(size))

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(seconds, size)
ax.set(xlabel="seconds", ylabel="size of the swarm (m)", ylim=(0, None))

# %% [markdown]
# **Change it**
# - Train the robots or write a program, and draw both swarms in one chart.
# - Draw how fast the robots are: the distance between two moments, `np.diff(trial.paths, axis=0)`.

