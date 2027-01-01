# title: Change the neural network
# about: Its kind and its size, and what evolution makes of it.
# group: training
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: evolution

# %% [markdown]
# ## Change the neural network
# The network is a setting inside `--controllers`. A `Perceptron` links every sensor to every wheel and nothing more, a `MultilayerPerceptron` has
# hidden nodes, and a `CTRNNMultilayer` also remembers what happened before.

# %%
from pybotevolver.studio import curves, train

trained_with = {}
for kind in ("Perceptron", "MultilayerPerceptron", "CTRNNMultilayer"):
    other = experiment.copy()
    network = other["--controllers"].sub("network")
    network.set("classname", kind)
    network.set("hidden_nodes", 5)
    other["--controllers"].set("network", network)
    trained_with[kind] = train(other, name=kind, live=False)
    print(kind, "has", len(trained_with[kind].best_genome), "weights")

curves(trained_with)

# %% [markdown]
# **Change it**
# - Which task needs memory? Try the same with *Collect food*.
# - One training each is not a fair comparison. The example *Compare two ideas fairly* shows how to do it well.

