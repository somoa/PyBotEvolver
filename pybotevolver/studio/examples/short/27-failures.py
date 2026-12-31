# title: Break some robots
# about: How well the swarm does when robots stop or go blind halfway.
# group: simulator
# start: {"task": "gather", "world": {"robots": 8}, "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: wheels, evolution, !fly

# %% [markdown]
# ## Break some robots
# A swarm should go on when a few robots fail. `stopped` robots stand still from halfway through the trial, and `blind` ones sense nothing any more.

# %%
from pybotevolver.studio import evaluate, train, watch

healthy = train(experiment)

# %%
watch(healthy, stopped=2, blind=1)

# %%
import matplotlib.pyplot as plt

broken = [0, 1, 2, 3, 4]
means = [evaluate(healthy, stopped=n).mean for n in broken]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(broken, means, marker="o")
ax.set(xlabel="robots that stop halfway", ylabel="score", xticks=broken)

# %% [markdown]
# **Change it**
# - Do the same with `blind`. Which is worse for this task?
# - The robots never saw a failure in training. The manual, under *Robot failures*, tells how to train with them.

