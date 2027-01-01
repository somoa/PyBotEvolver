# title: A sensor with directions
# about: A class that lets robots see a new kind of thing around them.
# group: extend
# start: {"task": "light", "world": {"robots": 6}}
# needs: light, wheels, !fly

# %% [markdown]
# ## A sensor with directions
# The light sensor already knows about range, angles and directions. A class that builds on it only says **what there is to see**: `targets`
# returns the places, and which of them count. This sensor sees the four corners of the arena.

# %%
import numpy as np
from pybotevolver.registry import register
from pybotevolver.sim.sensors import LightTypeSensor
from pybotevolver.studio import by_hand, watch, with_sensor


@register("sensor")
class CornerSensor(LightTypeSensor):
    """Senses the corners of the arena."""

    def targets(self):
        w = self.world
        corners = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * [w.width / 2, w.height / 2]
        places = np.broadcast_to(corners, (w.num_envs, 4, 2))               # the same in every world
        return places, np.ones((w.num_envs, 4), dtype=bool)                 # all of them can be seen


# the settings are those of the light sensor
with_corners = with_sensor(experiment, "CornerSensor", range=3, num_sensors=8, angle=45)


def to_a_corner(me):
    corner = me.sense("CornerSensor")
    if corner.strongest > 0.85:
        return                                                       # close enough: stand still
    if corner.front == corner.strongest:
        me.wheels(1, 1)
    elif corner.left > corner.right:
        me.wheels(-0.4, 0.4)
    else:
        me.wheels(0.4, -0.4)


cornered = by_hand(with_corners, to_a_corner)
watch(cornered)

# %% [markdown]
# **Change it**
# - Let the robots see only corners without a robot in them. The second array that `targets` returns decides that.
# - Add a setting: read it in `__init__` with `args.float("name", 1.0)`, after `super().__init__(world, robot, sid, args)`.

