"""Ready-made tasks for Gymnasium: ``gym.make("pybotevolver/Phototaxis-v0")`` and, for many worlds at once,
``gym.make_vec("pybotevolver/Phototaxis-v0", num_envs=64)``.

``pybotevolver/Experiment-v0`` runs any experiment: ``gym.make("pybotevolver/Experiment-v0", experiment="my.conf")``.
``import pybotevolver.rl`` makes them known to Gymnasium.
"""
from __future__ import annotations

from functools import partial

import gymnasium as gym

from .. import components
from .env import RobotEnv, RobotVectorEnv


def phototaxis(num_robots: int = 1):
    """Reach a light at a random place in a walled arena of 4 m by 4 m."""
    pb = components.find
    return components.Experiment(
        robot=pb("DifferentialDrive")(num_robots=num_robots, sensors=[
            pb("LightType")(range=5, num_sensors=4, angle=90),
            pb("WallRay")(range=0.5, num_sensors=4, angle=90)], actuators=[pb("TwoWheel")(max_speed=0.25)]),
        environment=pb("PhototaxisEnvironment")(width=4, height=4, arena=True, steps=300),
        evaluation=pb("PhototaxisEvaluationFunction")())


def aggregation(num_robots: int = 5):
    """Gather, from random places, with robots that sense each other."""
    pb = components.find
    return components.Experiment(
        robot=pb("DifferentialDrive")(num_robots=num_robots, sensors=[
            pb("RobotSensor")(range=4, num_sensors=4, angle=90)], actuators=[pb("TwoWheel")(max_speed=0.25)]),
        environment=pb("Scattered")(width=4, height=4, arena=True, steps=300),
        evaluation=pb("Aggregation")(distance=2))


def foraging(num_robots: int = 3):
    """Find prey, pick it up and carry it to the nest. Picking it up and getting closer to the nest counts a little."""
    pb = components.find
    return components.Experiment(
        robot=pb("DifferentialDrive")(num_robots=num_robots, sensors=[
            pb("PreyCarried")(), pb("NestSensor")(range=4, num_sensors=4, angle=90),
            pb("PreySensor")(range=1.5, num_sensors=4, angle=90)],
            actuators=[pb("TwoWheel")(max_speed=0.25), pb("PreyPicker")()]),
        environment=pb("RoundForage")(num_prey=15, nest_limit=0.4, forage_limit=1.8, start_spread=0.36, width=4, height=4,
                                      arena=True, steps=600),
        evaluation=pb("GuidedForaging")())


TASKS = {"Phototaxis-v0": phototaxis, "Aggregation-v0": aggregation, "Foraging-v0": foraging}


def _make(task, env_class, num_robots=None, **settings):
    return env_class(task() if num_robots is None else task(num_robots), **settings)


def register_envs() -> None:
    """Tell Gymnasium about the tasks. Calling it again changes nothing."""
    makers = {name: [partial(_make, task, c) for c in (RobotEnv, RobotVectorEnv)] for name, task in TASKS.items()}
    makers["Experiment-v0"] = [RobotEnv, RobotVectorEnv]
    for name, (one, many) in makers.items():
        if f"pybotevolver/{name}" not in gym.registry:
            gym.register(f"pybotevolver/{name}", entry_point=one, vector_entry_point=many)

