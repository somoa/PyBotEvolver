# title: Do things in turn
# about: A robot that drives a square, with me.time as its clock.
# group: program
# start: {"task": "light", "world": {"robots": 3}}
# needs: wheels

# %% [markdown]
# ## Do things in turn
# A program is called 10 times per second, for every robot. It never waits: it looks at the clock and decides what to do **now**.
# `me.time % 5` starts again from 0 every 5 seconds, so it tells how far the robot is in its round.

# %%
from pybotevolver.studio import by_hand, watch


def square(me):
    if me.time % 5 < 4:              # the first 4 seconds of every 5
        me.wheels(0.6, 0.6)          # straight on
    else:                            # the last second
        me.wheels(0.314, -0.314)     # turn on the spot, about 90 degrees


squares = by_hand(experiment, square)
watch(squares)

# %% [markdown]
# **Change it**
# - Make it a triangle. How long must the turn last?
# - The corners are not exact. Real wheels slip, and so do these: which sensor could the robot use instead of the clock?

