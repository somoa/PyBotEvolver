# title: Let robots talk
# about: Kilobots pass a message on until the whole swarm knows it.
# group: program
# start: {"task": "spread", "robot": "kilobot"}
# needs: KilobotMessageActuator, motors

# %% [markdown]
# ## Let robots talk
# A Kilobot can send a number from 0 to 1, and hears the robot closest to it. At first only robot 0 knows the news. Who hears it
# remembers it and passes it on. Robots that know **stand still**, so you can see the message travel through the swarm.

# %%
from pybotevolver.studio import by_hand, watch


def news(me):
    closeness, crowd, message = me.sense("KilobotNeighborSensor")      # three values, not directions
    if me.number == 0 or message > 0.5:
        me.memory["knows"] = True

    if me.memory.get("knows"):
        me.say(1)                                                      # and no motors: stand still
    elif int(me.time / 4 + me.number) % 2:                             # a Kilobot walks by curving left and right in turn
        me.motors(0.8, 0)
    else:
        me.motors(0, 0.8)


spreading = by_hand(experiment, news)
watch(spreading)

# %% [markdown]
# Click a robot in the picture: it shows the number that it hears and the one that it says.
#
# **Change it**
# - Let the robots that know walk on instead. Does the news travel faster?
# - Let robots forget after 20 seconds. Can the news stay in the swarm?

