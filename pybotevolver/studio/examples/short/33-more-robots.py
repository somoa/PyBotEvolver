# title: Test with more robots
# about: Train with a few robots and see whether it works with many.
# group: training
# start: {"task": "gather", "world": {"robots": 5}, "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: evolution, !fly

# %% [markdown]
# ## Test with more robots
# All robots use the same network, so a network trained with 5 robots can drive 15. Whether they still do the task is another question,
# and a good test of a swarm.

# %%
from pybotevolver.studio import evaluate, train

few = train(experiment)

# %%
import matplotlib.pyplot as plt

sizes = [3, 5, 8, 12, 16]
by_size = [evaluate(few, robots=n) for n in sizes]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.errorbar(sizes, [s.mean for s in by_size], [s.sd for s in by_size], marker="o", capsize=4)
ax.set(xlabel="robots", ylabel="score", xticks=sizes)

# %%
from pybotevolver.studio import watch

watch(few, robots=16)

# %% [markdown]
# **Change it**
# - Train with 12 robots and test with 5. Is it easier to go from many to few?
# - Is the score fair for big swarms? Look at the trial before you trust the number.

