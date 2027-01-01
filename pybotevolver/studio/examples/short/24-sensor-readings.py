# title: Plot what a robot senses
# about: Record a sensor during a trial and draw it.
# group: simulator
# start: {"task": "light"}
# needs: light, wheels

# %% [markdown]
# ## Plot what a robot senses
# When a program does something odd, look at what the robot could know. The sensors are in `sim.robot.sensors`, and `readings`
# has the shape (worlds, robots, directions).

# %%
import matplotlib.pyplot as plt
import numpy as np
from pybotevolver import make_simulator
from pybotevolver.studio import by_hand


def spin(me):
    me.wheels(0.3, -0.3)        # turn on the spot: the light goes round the robot


spinning = make_simulator(by_hand(experiment, spin), seeds=[1])
eye = next(s for s in spinning.robot.sensors if type(s).__name__ == "LightTypeSensor")

seen = []
for step in range(spinning.steps):
    spinning.step()
    seen.append(eye.readings[0, 0].copy())       # world 0, robot 0
seen = np.array(seen)                            # (steps, directions)

fig, ax = plt.subplots(figsize=(7, 3))
seconds = np.arange(len(seen)) * spinning.world.dt
for k, angle in enumerate(np.degrees(eye.angles)):
    ax.plot(seconds, seen[:, k], label=f"{angle:.0f}°")
ax.set(xlabel="seconds", ylabel="reading")
ax.legend(title="direction", frameon=False)

# %% [markdown]
# **Change it**
# - 0° is the front and 90° the left. Which way does the robot turn, and how long does a round take?
# - Use your own program instead of `spin` and find the moment where it goes wrong.

