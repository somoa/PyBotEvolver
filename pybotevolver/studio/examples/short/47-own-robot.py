# title: A new kind of robot
# about: Another way to move: a robot that slides on ice.
# group: extend
# start: {"task": "light", "training": {"population": 40, "generations": 15, "samples": 2}}
# needs: light, wheels, evolution, !fly

# %% [markdown]
# ## A new kind of robot
# A robot class says how the body moves. Built on `DifferentialDriveRobot` it keeps the wheels, the sensors and the collisions, and only changes `move`.
# This one slides: it keeps most of the speed that it had, whatever the wheels do.

# %%
import numpy as np
from pybotevolver.registry import register
from pybotevolver.sim.robots import DifferentialDriveRobot
from pybotevolver.studio import watch


@register("robot")
class IceRobot(DifferentialDriveRobot):
    def __init__(self, world, args):
        super().__init__(world, args)
        self.grip = args.float("grip", 0.1)                     # 1 is a normal floor
        self.sliding = np.zeros((world.num_envs, world.num_robots, 2))          # metres per step

    def move(self):
        w = self.world
        before = w.robot_pos.copy()
        super().move()                                          # where wheels on a normal floor would take it
        wanted = w.robot_pos - before
        self.sliding += self.grip * (wanted - self.sliding)
        w.robot_pos[:] = np.where(w.robot_active[..., None], before + self.sliding, w.robot_pos)


on_ice = experiment.copy()
on_ice["--robots"].set("classname", "IceRobot")
on_ice["--robots"].set("grip", 0.05)
watch(on_ice)

# %%
from pybotevolver.studio import evaluate, train

normal, skater = train(experiment), train(on_ice)
print("trained on a normal floor, on ice:", evaluate(on_ice, normal.best_genome).mean.__round__(3))
print("trained on ice, on ice:           ", evaluate(skater).mean.__round__(3))

# %% [markdown]
# **Change it**
# - Make the floor slippery only in one half of the arena.
# - For a real robot, put its size and speed in: `radius` in `--robots` and `max_speed` in the `TwoWheelActuator`.

