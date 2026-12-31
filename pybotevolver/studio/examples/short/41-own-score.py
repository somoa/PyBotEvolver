# title: Your own score
# about: A function that gives points to every robot in every step.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 20, "samples": 2}}
# needs: evolution, wheels, !fly

# %% [markdown]
# ## Your own score
# Training makes robots do what gives points, so a new score is a new behaviour. The function gets the world after every step and returns a number for
# every robot, an array of shape (worlds, robots). Here robots get points for driving fast near the middle.

# %%
import numpy as np
from pybotevolver.studio import train, with_fitness


def fast_in_the_middle(world):
    from_middle = np.linalg.norm(world.robot_pos, axis=-1)          # metres, for every robot of every world
    speed = world.wheel.mean(axis=-1)                               # metres per second, below 0 for backwards
    return np.where(from_middle < 1, speed / 0.25, 0)               # 1 point is full speed (0.25 m/s)


racing = with_fitness(experiment, fast_in_the_middle)
racers = train(racing)

# %% [markdown]
# **Change it**
# - Take points away when a robot touches something: `- world.collided`.
# - Robots often find a trick that you did not think of. Did yours? How would you change the score?

