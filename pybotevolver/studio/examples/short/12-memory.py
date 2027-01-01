# title: Remember something
# about: A robot with two states, search and rest, kept in me.memory.
# group: program
# start: {"task": "light"}
# needs: light, wheels

# %% [markdown]
# ## Remember something
# Variables inside a program are forgotten after every step. What a robot must keep goes in `me.memory`, a dict of its own.
# Here it holds a **state**: robots search for the light, rest there for 3 seconds, and search again.

# %%
from pybotevolver.studio import by_hand, watch


def search_and_rest(me):
    state = me.memory.get("state", "search")          # "search" is what a robot starts with
    light = me.sense("light")

    if state == "search":
        if light.strongest > 0.9:                     # there: change to the other state
            me.memory["state"] = "rest"
            me.memory["since"] = me.time
        elif light.left > light.right:
            me.wheels(0.2, 0.8)
        else:
            me.wheels(0.8, 0.2)

    elif state == "rest":                             # says nothing to the wheels, so it stands still
        if me.time - me.memory["since"] > 3:
            me.memory["state"] = "search"


resting = by_hand(experiment, search_and_rest)
watch(resting)

# %% [markdown]
# **Change it**
# - Robots that wake up are still at the light. Add a third state, `"leave"`, that drives away for a few seconds.
# - Let robots rest longer the more often they have been there. What else must they remember?

