# title: Use numbers instead of yes and no
# about: Slow down little by little on the way to the light, and stop in time.
# group: program
# start: {"task": "light"}
# needs: light, wheels, !fly

# %% [markdown]
# ## Use numbers instead of yes and no
# A reading is not only "there" or "not there". It grows from 0 to 1 as the robot comes nearer, so it can **be** the speed, or a part of it.
# This robot is fast when the light is far away and slows down on the way. Engineers call this proportional control.

# %%
from pybotevolver.studio import by_hand, evaluate, watch


def arrive(me):
    light = me.sense("light")
    if light.front == light.strongest:              # the light is in front
        speed = 4 * (1 - light.strongest)           # 0 at the light. Above 1 means full speed
        me.wheels(speed, speed)
    elif light.left > light.right:
        me.wheels(-0.4, 0.4)
    else:
        me.wheels(0.4, -0.4)


arriving = by_hand(experiment, arrive)
watch(arriving)

# %%
evaluate(arriving)

# %% [markdown]
# **Change it**
# - Try 1 and 20 instead of 4. Which one is too careful, and which one brakes too late?
# - Turn with a number too: more slowly when the light is far away.

