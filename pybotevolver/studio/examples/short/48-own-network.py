# title: Your own neural network
# about: From the numbers of the sensors to the numbers of the wheels.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: evolution, wheels

# %% [markdown]
# ## Your own neural network
# A network says how many weights it needs, takes them from the genome, and turns inputs into outputs from 0 to 1. Evolution does the rest.
# Every world tests another genome, so weights start with the world: `(worlds, outputs, inputs)`. This network has one layer, and a **memory**
# that mixes every output with the one before.

# %%
import numpy as np
from pybotevolver.controllers.networks import NeuralNetwork
from pybotevolver.registry import register
from pybotevolver.studio import train


@register("network")
class SlowNetwork(NeuralNetwork):
    def __init__(self, n_inputs, n_outputs, args):
        super().__init__(n_inputs, n_outputs, args)
        self.keep = args.float("keep", 0.7)                               # how much of the last output stays
        self.genome_length = (n_inputs + 1) * n_outputs                   # a weight for each input, and one more

    def set_weights(self, weights, n_robots):
        w = np.asarray(weights).reshape(len(weights), self.n_outputs, self.n_inputs + 1)
        self.bias, self.w, self.n_robots = w[..., 0], w[..., 1:], n_robots
        self.reset()

    def reset(self):                                                      # at the start of a trial
        self.last = np.full((len(self.w), self.n_robots, self.n_outputs), 0.5)

    def propagate(self, inputs):                                          # (worlds, robots, inputs)
        total = np.einsum("eoi,eni->eno", self.w, inputs) + self.bias[:, None]
        new = 1 / (1 + np.exp(-total))
        self.last = self.keep * self.last + (1 - self.keep) * new
        return self.last


slow = experiment.copy()
slow["--controllers"].set("network", "classname=SlowNetwork, keep=0.7, inputs=auto, outputs=auto")
slow_trained = train(slow)

# %% [markdown]
# **Change it**
# - Try `keep=0` and `keep=0.95`. When does memory help, and when does it make the robots too slow?
# - Let evolution choose how much to keep: one more weight for each output.

