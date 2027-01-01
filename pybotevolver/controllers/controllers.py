"""Robot controllers. A controller drives every robot of every world in one call."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..config import Args
from ..registry import register, lookup
from .nn_io import build_inputs, build_outputs


class Controller:
    evolvable = False

    def __init__(self, world, robot, args: Args):
        self.world = world
        self.robot = robot
        self.args = args

    @property
    def genome_length(self) -> int:
        return 0

    def set_genomes(self, genomes: np.ndarray) -> None:
        pass

    def reset(self) -> None:
        pass

    def control_step(self) -> None:
        pass


@register("controller")
class DummyController(Controller):
    pass


@register("controller")
class RandomRobotController(Controller):
    """Sets random wheel speeds every step (useful for testing environments)."""

    def __init__(self, world, robot, args):
        super().__init__(world, robot, args)
        from ..sim.actuators import TwoWheelActuator
        self.wheels = robot.actuator_by_type(TwoWheelActuator)

    def control_step(self):
        if self.wheels is not None:
            u = self.world.rng.random((self.world.num_envs, self.world.num_robots, 2))
            self.wheels.set_wheel_values(u[..., 0], u[..., 1])


@register("controller")
class NeuralNetworkController(Controller):
    evolvable = True

    def __init__(self, world, robot, args):
        super().__init__(world, robot, args)
        net_args = args.sub("network") or Args("classname=CTRNNMultilayer,inputs=auto,outputs=auto")
        self.inputs = build_inputs(robot, net_args)
        self.outputs = build_outputs(robot, net_args)
        n_in = sum(i.n for i in self.inputs)
        n_out = sum(o.n for o in self.outputs)
        cls = lookup("network", net_args.classname() or "CTRNNMultilayer")
        self.network = cls(n_in, n_out, net_args)
        if args.bool("java_math") or getattr(world, "java_math", False):
            self.network.java_math = True
        self.extra = [c for c in list(robot.sensors) + list(robot.actuators) if c.number_extra_parameters() > 0]
        self._genome_length = self.network.genome_length + sum(c.number_extra_parameters() for c in self.extra)
        self._has_weights = False
        fixed = args.floats("weights")
        if fixed is not None:
            self.set_genomes(np.tile(np.asarray(fixed), (world.num_envs, 1)))

    @property
    def genome_length(self) -> int:
        return self._genome_length

    def set_genomes(self, genomes: np.ndarray) -> None:
        genomes = np.asarray(genomes, dtype=float)
        if genomes.ndim == 1:
            genomes = np.tile(genomes, (self.world.num_envs, 1))
        if genomes.shape[1] != self._genome_length:
            raise ValueError(f"Found {genomes.shape[1]} weights, but need {self._genome_length} "
                             f"({self.network.n_inputs} inputs, {self.network.n_outputs} outputs)")
        self.network.set_weights(genomes[:, :self.network.genome_length], self.world.num_robots)
        # extra evolvable parameters are read backwards from the end of the genome (as in Java)
        idx = genomes.shape[1] - 1
        for c in self.extra:
            k = c.number_extra_parameters()
            params = genomes[:, idx - np.arange(k)]
            c.set_extra_parameters(params)
            idx -= k
        self._has_weights = True

    def reset(self):
        self.network.reset()

    def control_step(self):
        if not self._has_weights:
            raise ValueError("The neural network has no weights yet. Give make_simulator a genome, "
                             f"or call set_genomes with an array (worlds, {self._genome_length})")
        x = np.concatenate([i.values() for i in self.inputs], axis=-1) if self.inputs else \
            np.zeros((self.world.num_envs, self.world.num_robots, 0))
        y = self.network.propagate(x)
        k = 0
        for o in self.outputs:
            o.apply(y[..., k:k + o.n])
            k += o.n


def create_controller(world, robot, args: Optional[Args]) -> Controller:
    if args is None:  # no --controllers section: a CTRNN wired to every sensor and actuator
        return NeuralNetworkController(world, robot, Args())
    cls = lookup("controller", args.classname() or "NeuralNetworkController")
    return cls(world, robot, args)
