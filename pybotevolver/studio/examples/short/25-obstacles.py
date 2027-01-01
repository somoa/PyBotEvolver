# title: Build walls into the arena
# about: Obstacles between the robots and the light.
# group: simulator
# start: {"task": "light"}
# needs: light, wheels, !fly

# %% [markdown]
# ## Build walls into the arena
# A wall is four numbers: the middle (x, y), the width and the height, in metres. The middle of the arena is (0, 0).
# With walls it is best to fix where the light and the robots start, or a robot can start inside one.

# %%
from pybotevolver.studio import by_hand, watch

maze = experiment.copy()
world = maze["--environment"]
world.set("walls", "0,0.3,0.1,2; -0.5,-0.7,1.1,0.1")            # two walls, with a ; between them
world.set("lightposition", "1.4,0.3")
world.set("startposition", "-1.2,0.3")
world.set("start_spread", 0.4)                                  # robots start within 0.4 m of that point


def to_the_light(me):
    light = me.sense("light")
    if light.front == light.strongest:
        me.wheels(1, 1)
    elif light.left > light.right:
        me.wheels(-0.4, 0.4)
    else:
        me.wheels(0.4, -0.4)


stuck = by_hand(maze, to_the_light)
watch(stuck)

# %% [markdown]
# The robots see the light through the wall and push against it.
#
# **Change it**
# - Give them a sensor for walls, as in the example *Keep away from walls*, and let them find the way round.
# - Can evolution find it? Train `maze`.

