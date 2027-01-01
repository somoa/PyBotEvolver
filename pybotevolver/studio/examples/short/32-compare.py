# title: Compare two ideas fairly
# about: Train each several times, because one training can be luck.
# group: training
# start: {"task": "light", "training": {"population": 30, "generations": 12, "samples": 2}}
# needs: evolution

# %% [markdown]
# ## Compare two ideas fairly
# Evolution uses chance, so the same experiment gives another score with another random seed. Train each idea with several seeds, test all of them on
# new layouts, and look at every result and not only at the best one.

# %%
from pybotevolver.studio import evaluate, train

changed = experiment.copy()
changed["--population"].set("mutation_rate", 0.4)

results = {"as it was": [], "more mutation": []}
for label, idea in (("as it was", experiment), ("more mutation", changed)):
    for seed in (1, 2, 3, 4):
        repeat = idea.copy()
        repeat["--random-seed"] = str(seed)
        results[label].append(evaluate(train(repeat, name=f"{label}, seed {seed}", live=False)).mean)

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 3))
for y, (label, scores_of_idea) in enumerate(results.items()):
    ax.plot(scores_of_idea, [y] * len(scores_of_idea), "o", alpha=0.6)
    ax.text(sum(scores_of_idea) / len(scores_of_idea), y + 0.15, "average", ha="center", size=8)
ax.set(yticks=range(len(results)), yticklabels=list(results), xlabel="score on new layouts", ylim=(-0.5, 1.5))

# %% [markdown]
# **Change it**
# - Do the dots of the two ideas overlap? Then you cannot say yet which is better. Use more seeds.
# - Compare something else, such as 3 and 10 hidden nodes, or two sizes of the population.

