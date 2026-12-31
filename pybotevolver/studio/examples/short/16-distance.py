# title: Keep a distance to each other
# about: Come closer when far away and back off when too close.
# group: program
# start: {"task": "gather", "world": {"robots": 8}}
# needs: robots, wheels

# %% [markdown]
# ## Keep a distance to each other
# Many swarm behaviours are this one rule: go to the others, but not **too** close. The reading grows from 0 to 1 as another robot
# comes near, so one number, the wished closeness, decides between the two.

# %%
from pybotevolver.studio import by_hand, watch

WISHED = 0.9          # these robots see 4 m far, so 0.9 is 0.4 m away: a tenth of 4 m


def keep_distance(me):
    others = me.sense("robots")
    if others.strongest == 0:                                # alone: drive in a wide circle to find someone
        me.wheels(1, 0.8)
    elif others.strongest > WISHED:                          # too close
        if others.front == others.strongest:
            me.wheels(-0.5, -0.4)                            # back off
        else:
            me.wheels(0.3, 0.3)                              # they are beside or behind: move on slowly
    elif others.front == others.strongest:                   # far away and in front: go there
        me.wheels(0.8, 0.8)
    elif others.left > others.right:                         # far away: turn to them
        me.wheels(-0.4, 0.4)
    else:
        me.wheels(0.4, -0.4)


keeping = by_hand(experiment, keep_distance)
watch(keeping)

# %% [markdown]
# **Change it**
# - Try 0.8 and 0.95 for `WISHED`. Which distances do you expect?
# - The robots form several small groups and not one. Why? Think of what a robot does once it has found a partner.
# - Click a robot in the picture and look at what it senses while it turns round.

