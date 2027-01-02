"""Example plugin: a custom sensor, environment and fitness function (docs/extending.md)."""
import numpy as np
from pybotevolver.registry import register
from pybotevolver.sim.sensors import Sensor
from pybotevolver.sim.environments import Environment
from pybotevolver.evolution.evaluation import EvaluationFunction


@register("sensor")
class DistanceToCentreSensor(Sensor):
    """One value: closeness to the arena centre, 1 at the centre, 0 at `range` or beyond."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 2.0)

    def update(self):
        w = self.world
        d = np.linalg.norm(w.robot_pos, axis=-1)                       # (worlds, robots)
        self.readings = np.clip(1 - d / self.range, 0, 1)[..., None]    # (worlds, robots, 1)


@register("environment")
class CornerEnvironment(Environment):
    """Robots start in a random corner of a square arena with a nest marking the centre."""

    def __init__(self, world, args):
        super().__init__(world, args)
        self.corner_margin = args.float("margin", 0.3)

    def setup(self):
        super().setup()
        w = self.world
        u = w.per_world_uniform(1)[:, 0]                 # one random number per world, from its seed
        corner = np.floor(u * 4).astype(int)
        sx = np.where(corner % 2 == 0, -1, 1)
        sy = np.where(corner < 2, -1, 1)
        offset = 0.25 * np.arange(w.num_robots)                  # line the robots up so they do not overlap
        w.robot_pos[..., 0] = sx[:, None] * (w.width / 2 - self.corner_margin - offset)
        w.robot_pos[..., 1] = sy[:, None] * (w.height / 2 - self.corner_margin)
        w.add_nests(np.zeros((1, 2)), 0.3)              # a nest at the centre, so NestSensor can see it
        self.time_at_centre = self.counter("time_at_centre")

    def update(self):
        w = self.world
        at_centre = (np.linalg.norm(w.robot_pos, axis=-1) < 0.3) & w.robot_active
        self.time_at_centre += at_centre.sum(-1)


@register("evaluation")
class GoToCentreEvaluationFunction(EvaluationFunction):
    """Fraction of robot-steps spent near the centre, minus a penalty for hitting walls."""

    def update(self, simulator):
        w = simulator.world
        near = (np.linalg.norm(w.robot_pos, axis=-1) < 0.3) & w.robot_active
        self.total += (near.sum(-1) - 0.5 * (w.collided & w.robot_active).sum(-1)) / (w.num_robots * w.steps)
