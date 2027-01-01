# title: Give robots different roles
# about: One leader that knows the way, and followers that do not.
# group: program
# start: {"task": "light", "world": {"robots": 6}}
# needs: light, robots, wheels

# %% [markdown]
# ## Give robots different roles
# All robots run the same program, but `me.number` tells them apart. Robot 0 follows the light. The others never look at it and only follow
# their neighbours. Roles can be split into functions, which get `me` too.

# %%
from pybotevolver.studio import by_hand, evaluate, watch


def steer(me, reading, speed):
    if reading.strongest > 0 and reading.front == reading.strongest:
        me.wheels(speed, speed)
    elif reading.left > reading.right:
        me.wheels(-0.3, 0.3)
    else:
        me.wheels(0.3, -0.3)                            # also when nothing is in sight: look around


def team(me):
    if me.number == 0:
        steer(me, me.sense("light"), speed=0.4)         # the leader drives slowly, so that others can follow
    else:
        steer(me, me.sense("robots"), speed=1)


led = by_hand(experiment, team)
watch(led)

# %%
evaluate(led)

# %% [markdown]
# **Change it**
# - Take 2 or 3 leaders: `me.number < 3`. How many does the swarm need?
# - What happens to the followers if the leader breaks down? Try `watch(led, stopped=3)`.

