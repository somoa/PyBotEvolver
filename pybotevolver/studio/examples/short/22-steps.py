# title: Run the simulator yourself
# about: Take the steps of a trial one by one and look into the world.
# group: simulator
# start: {"task": "light"}
# needs: light, wheels

# %% [markdown]
# ## Run the simulator yourself
# `watch` and `evaluate` hide the simulator. With `make_simulator` you take the steps, and can read everything between them.
# Arrays start with the world, because many can run side by side: `world.robot_pos[0]` are the positions in the first one.

# %%
import numpy as np
from pybotevolver import make_simulator
from pybotevolver.studio import by_hand


def curve(me):
    me.wheels(0.8, 0.6)


sim = make_simulator(by_hand(experiment, curve), seeds=[1])      # one seed, one world
world = sim.world

for step in range(sim.steps):
    sim.step()
    if step % 100 == 0:
        x, y = world.robot_pos[0, 0]                             # world 0, robot 0
        print(f"after {world.time * world.dt:4.1f} s robot 0 is at x={x:.2f}, y={y:.2f}")

# %%
distance = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)
print("distance to the light at the end:", distance[0].round(2))
print("robots that touch something:", world.collided[0].sum())

# %% [markdown]
# **Change it**
# - Count in how many steps a robot touched something.
# - Move a robot by hand before the first step: `world.robot_pos[0, 0] = (0, 0)`.

