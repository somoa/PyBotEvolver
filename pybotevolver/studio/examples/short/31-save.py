# title: Save what was learned
# about: Keep a trained controller in files and use it another day.
# group: training
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: evolution

# %% [markdown]
# ## Save what was learned
# Training gives two things: the experiment, and the **genome**, a list of numbers that are the weights of the network. Save both and nothing is lost.

# %%
import numpy as np
from pybotevolver.studio import train

learned = train(experiment)
learned.experiment.save("my-robots.conf")
np.save("my-robots.npy", learned.best_genome)
print(len(learned.best_genome), "weights saved")

# %%
from pybotevolver import load_config
from pybotevolver.studio import evaluate, watch

loaded, weights = load_config("my-robots.conf"), np.load("my-robots.npy")
watch(loaded, weights)

# %%
evaluate(loaded, weights)

# %% [markdown]
# **Change it**
# - Change one weight a lot, such as `weights[0] += 10`, and test again. Do all weights matter as much?
# - Let the saved robots drive in a bigger arena.

