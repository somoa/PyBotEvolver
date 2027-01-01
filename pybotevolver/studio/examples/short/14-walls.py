# title: Keep away from walls
# about: Add a sensor that sees walls, and turn before touching one.
# group: program
# start: {"task": "light", "world": {"robots": 6}}
# needs: wheels, !fly, !walls

# %% [markdown]
# ## Keep away from walls
# These robots cannot see walls, so first they get a sensor for it. `with_sensor` makes a copy of the experiment and leaves the first one as it was.
# The order of the `if`s is the order of what matters most: not crashing comes first.

# %%
from pybotevolver.studio import by_hand, watch, with_sensor

with_eyes = with_sensor(experiment, "WallRaySensor", range=0.6, numbersensors=8, angle=45)


def explorer(me):
    walls = me.sense("walls")
    if walls.front > 0.3:                      # 0 is nothing within 0.6 m, 1 is touching
        if walls.left > walls.right:
            me.wheels(0.5, -0.5)               # turn right, away from the wall
        else:
            me.wheels(-0.5, 0.5)
    else:
        me.wheels(1, 1)


exploring = by_hand(with_eyes, explorer)
watch(exploring)

# %% [markdown]
# **Change it**
# - Turn earlier or later: change 0.3. When do the robots start to touch the walls?
# - They still bump into each other. Which sensor sees other robots?

