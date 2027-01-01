# title: Your own sensor
# about: A function that tells every robot one more thing.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: light, wheels, evolution, !fly

# %% [markdown]
# ## Your own sensor
# A sensor is a function too. It returns what every robot reads, best from 0 to 1. This one is a compass: 1 when the robot points to the right
# of the picture, 0 when it points to the left. A program reads it by the name of the function, and a network gets it as one more input.

# %%
import numpy as np
from pybotevolver.studio import by_hand, watch, with_sensor


def compass(world):
    return (np.cos(world.robot_ori) + 1) / 2          # (worlds, robots)


with_compass = with_sensor(experiment, compass)


def go_east(me):
    if me.sense("compass")[0] > 0.98:                 # a list with one value
        me.wheels(1, 1)
    else:
        me.wheels(0.3, -0.3)


going_east = by_hand(with_compass, go_east)
watch(going_east)

# %%
from pybotevolver.studio import train

with_compass_trained = train(with_compass)            # evolution gets the new input by itself

# %% [markdown]
# **Change it**
# - Add noise, as in a real compass: `+ world.rng.normal(0, 0.05, world.robot_ori.shape)`.
# - Return two values, the cosine and the sine, with `with_sensor(experiment, compass, values=2)`.

