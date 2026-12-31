# title: Wander at random
# about: Search a place without a plan, with me.random().
# group: program
# start: {"task": "light", "world": {"robots": 5, "light_range": 1.0}}
# needs: wheels

# %% [markdown]
# ## Wander at random
# When a robot senses nothing, a random walk is a good way to search. New random numbers in **every** step cancel out and the robot goes nearly
# straight, so this one draws a new turn only now and then, and keeps it.

# %%
from pybotevolver.studio import by_hand, watch


def wander(me):
    if me.time >= me.memory.get("until", 0):              # time for a new turn
        me.memory["turn"] = me.random() - 0.5             # from -0.5 (right) to 0.5 (left)
        me.memory["until"] = me.time + 1 + 2 * me.random()      # keep it for 1 to 3 seconds
    turn = me.memory["turn"]
    me.wheels(0.7 - turn, 0.7 + turn)


wandering = by_hand(experiment, wander)
paths = watch(wandering)
paths

# %%
paths.plot()       # where every robot has been

# %% [markdown]
# **Change it**
# - Compare short and long times between turns. Which robots visit more of the arena?
# - Stop wandering as soon as the robot senses what it is looking for.

