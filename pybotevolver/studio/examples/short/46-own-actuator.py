# title: A new ability for the robot
# about: An actuator, a turbo here, and how a network uses it.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: light, wheels, evolution, !fly

# %% [markdown]
# ## A new ability for the robot
# An actuator changes the world in `apply`, in every step. A network speaks to it through a small class with the same name and `NNOutput` at the end,
# which gets numbers from 0 to 1. This one is a turbo: twice the speed, but only for robots that switch it on.

# %%
import numpy as np
from pybotevolver.controllers.nn_io import NNOutput
from pybotevolver.registry import register
from pybotevolver.sim.actuators import Actuator
from pybotevolver.studio import train


@register("actuator")
class TurboActuator(Actuator):
    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.factor = args.float("factor", 2)
        self.on = np.zeros((world.num_envs, world.num_robots), dtype=bool)

    def apply(self):
        self.world.wheel[self.on] *= self.factor

    def switch_off(self, robots):               # robots that have broken down
        self.on[robots] = False


@register("nnoutput")
class TurboNNOutput(NNOutput):
    n = 1                                       # one neuron

    def apply(self, values):                    # (worlds, robots, 1)
        self.actuator.on = values[..., 0] > 0.5


fast = experiment.copy()
actuators = fast["--robots"].sub("actuators")
actuators.set("TurboActuator_9", "classname=TurboActuator, id=9, factor=2")       # after the wheels, with a new id
fast["--robots"].set("actuators", actuators)
with_turbo = train(fast)

# %% [markdown]
# **Change it**
# - Is the turbo worth it? Train `experiment` without it too, and compare the two with `evaluate`.
# - Make it cost something. Count how long each robot uses it, and switch it off after 5 seconds.

