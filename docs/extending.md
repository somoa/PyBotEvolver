# Extending the simulator

You can add sensors, actuators, environments, fitness functions, networks and
populations without changing PyBotEvolver itself. Write them in a Python file, register
them with a name, and list the file in the experiment's `--plugins` section.

The [Swarm Studio](studio.md#examples) has a runnable example of each part, under **Examples**, **Extend it**. There you can
write a class in a notebook cell and use it straight away, without a file.

A complete working example is in `examples/custom_task.py` and `examples/custom_task.conf`.

## Plugins

```text
--plugins custom_task.py                 # a file next to the experiment file
--plugins mylab.sensors, mylab.tasks     # or importable module names
```

Plugin files are loaded before the simulation is built, in every worker process.
Results folders store their absolute path, so `view` and `posteval` find them from anywhere.

Components register themselves with the `register` decorator. The kind is one of
`sensor`, `actuator`, `robot`, `environment`, `evaluation`, `controller`, `network`,
`nninput`, `nnoutput`, `population`, `executor` or
[`behaviour`](diversity.md#your-own-description).

```python
from pybotevolver.registry import register

@register("sensor", "OtherNameForIt")      # the class name always works, extra names are aliases
class MySensor(Sensor): ...
```

## How the simulation is organised

PyBotEvolver simulates many worlds at once. All state lives in one `World` object, in
arrays whose first axis is the world (`E` worlds in the table, `world.num_envs` in code) and whose second is the robot
(`N`, `world.num_robots`) or object. Your code should work on whole arrays with NumPy instead of
looping over robots. That is what keeps it fast.

| Array | Shape | Meaning |
|---|---|---|
| `robot_pos` | (E, N, 2) | x, y of every robot |
| `robot_ori` | (E, N) | Heading in radians |
| `robot_z` | (E, N) | Height (3D) |
| `robot_active` | (E, N) | False for robots that are not in this sample |
| `robot_working` | (E, N) | False once a robot has [broken down](failures.md). It is still there. |
| `robot_radius` | float | Body radius |
| `collided` | (E, N) | Touched something this step |
| `carrying` | (E, N) | Index of the carried prey, or −1 |
| `wheel` | (E, N, 2) | Current wheel speeds (2D) |
| `thrust` | (E, N, 3) | Forward speed, yaw rate, climb rate (3D) |
| `body_color` | (E, N, 3) | RGB colour |
| `prey_pos`, `prey_z` | (E, P, 2), (E, P) | Prey positions |
| `prey_active` | (E, P) | Prey that exist |
| `prey_carrier` | (E, P) | Robot carrying the prey, or −1 |
| `nest_pos`, `nest_z`, `nest_radius` | (E, K, 2), (E, K), (E, K) | Nests |
| `light_pos`, `light_on` | (E, L, 2), (E, L) | Light poles |
| `walls` | (E, W, 4) | Walls as centre x, centre y, width, height |
| `obstacles` | (E, O, 4) | 3D spheres as x, y, z, radius |
| `stats` | dict of (E,) arrays | Counters kept by the environment, such as `foraged` |
| `num_envs`, `num_robots`, `num_prey`, `steps`, `time`, `dt`, `width`, `height`, `dims`, `ceiling` | | Sizes and settings |
| `rng` | numpy Generator | For in-run noise |
| `per_world_uniform(shape)` | method | Random numbers drawn from each world's seed, for setting up worlds |

Each step runs in this order: sensors update, the controller runs, robots move and
actuators act, the environment updates, collisions are resolved, and fitness functions
update.

## A new sensor

Subclass `Sensor`, read the world in `update` and write `self.readings` with shape
`(E, N, values)`:

```python
import numpy as np
from pybotevolver.registry import register
from pybotevolver.sim.sensors import Sensor

@register("sensor")
class DistanceToCentreSensor(Sensor):
    """One value: closeness to the arena centre, 1 at the centre, 0 at `range` or beyond."""

    def __init__(self, world, robot, sid, args):
        super().__init__(world, robot, sid, args)
        self.range = args.float("range", 2.0)       # read parameters from the experiment file

    def update(self):
        w = self.world
        d = np.linalg.norm(w.robot_pos, axis=-1)                       # (worlds, robots)
        self.readings = np.clip(1 - d / self.range, 0, 1)[..., None]    # (worlds, robots, 1)
```

For a sensor with several values, set `self.n_values` and `self.nn_values` in `__init__`.
To make a cone sensor for a new kind of object, subclass `LightTypeSensor` and override
`targets()` to return the objects' positions `(E, T, 2)` and a validity mask `(E, T)`.
For 3D, also override `targets_z()`.

## A new environment

Subclass `Environment`. Read parameters in `__init__`, build the world in `setup` and
change it every step in `update`:

```python
from pybotevolver.sim.environments import Environment

@register("environment")
class CornerEnvironment(Environment):
    """Robots start in a random corner of a square arena with a nest marking the centre."""

    def __init__(self, world, args):
        super().__init__(world, args)             # handles steps, width, height, walls, arena
        self.corner_margin = args.float("margin", 0.3)

    def setup(self):
        super().setup()
        w = self.world
        u = w.per_world_uniform(1)[:, 0]          # one random number per world, from its seed
        corner = np.floor(u * 4).astype(int)
        sx = np.where(corner % 2 == 0, -1, 1)
        sy = np.where(corner < 2, -1, 1)
        offset = 0.25 * np.arange(w.num_robots)            # line the robots up so they do not overlap
        w.robot_pos[..., 0] = sx[:, None] * (w.width / 2 - self.corner_margin - offset)
        w.robot_pos[..., 1] = sy[:, None] * (w.height / 2 - self.corner_margin)
        w.add_nests(np.zeros((1, 2)), 0.3)        # a nest at the centre, so NestSensor can see it
        self.time_at_centre = self.counter("time_at_centre")

    def update(self):
        w = self.world
        at_centre = (np.linalg.norm(w.robot_pos, axis=-1) < 0.3) & w.robot_active
        self.time_at_centre += at_centre.sum(-1)
```

Use `w.per_world_uniform(...)` for anything random in `setup`. Worlds with the
same seed then start identically, which is what makes all genomes of a generation face
the same conditions. Use `w.rng` for randomness during the run.

Useful helpers: `w.allocate_prey(n, radius)`, `w.add_nests(positions, radius)`,
`w.add_lights(positions, radius)`, `w.add_walls(walls)`, `w.add_obstacles(spheres)`,
`self.counter(name)` (a per-world statistic) and `self.drop_prey_of_colliding_robots(...)`.

## A new fitness function

Subclass `EvaluationFunction`. `update` is called after every step. Add to
`self.total`, an array with one value per world:

```python
from pybotevolver.evolution.evaluation import EvaluationFunction

@register("evaluation")
class GoToCentreEvaluationFunction(EvaluationFunction):
    """Fraction of robot-steps spent near the centre, minus a penalty for hitting walls."""

    def update(self, simulator):
        w = simulator.world
        near = (np.linalg.norm(w.robot_pos, axis=-1) < 0.3) & w.robot_active
        self.total += (near.sum(-1) - 0.5 * (w.collided & w.robot_active).sum(-1)) / (w.num_robots * w.steps)
```

To compute the fitness only at the end, override `fitness()` instead and read the
environment's statistics, as `ForagingEvaluationFunction` does with
`world.stats["foraged"]`.

Then use the new components in an experiment:

```text
--plugins custom_task.py
--robots classname=DifferentialDriveRobot, num_robots=3,
    sensors=(DistanceToCentreSensor_1=(classname=DistanceToCentreSensor, range=3, id=1),
             NestSensor_2=(classname=NestSensor, range=4, num_sensors=4, id=2)),
    actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))
--environment classname=CornerEnvironment, arena, width=3, height=3, steps=400
--evaluation classname=GoToCentreEvaluationFunction
--population size=40, episodes=3, generations=20
```

## A new actuator

Subclass `Actuator`, store commands in an array and apply them in `apply()`. Pair it
with a network output that converts neuron values (0 to 1) into commands:

```python
from pybotevolver.sim.actuators import Actuator
from pybotevolver.controllers.nn_io import NNOutput

@register("actuator")
class BrakeActuator(Actuator):
    def __init__(self, world, robot, aid, args):
        super().__init__(world, robot, aid, args)
        self.brake = np.zeros((world.num_envs, world.num_robots), dtype=bool)

    def apply(self):
        self.world.wheel[self.brake] = 0.0

@register("nnoutput")
class BrakeNNOutput(NNOutput):       # found automatically: actuator name with NNOutput
    n = 1                            # neurons used

    def apply(self, v):              # v: (E, N, n) in [0, 1]
        self.actuator.brake = v[..., 0] > 0.5
```

A robot that [breaks down](failures.md) is stopped for you. If your actuator does anything else than move the
robot, also write `switch_off(self, robots)`, which gets the mask `(E, N)` of the broken robots before every
`apply` and should cancel their commands.

## Exporting your own network

[`pybotevolver export`](real-robots.md) asks the network for its weights with `spec()`. A network of your own
can be exported if `spec()` returns one of the two kinds that the exported programs know, `layers` or `ctrnn`.
See the networks in `pybotevolver/controllers/networks.py`. For another kind, add it to
`pybotevolver/deploy/runtime.py` (Python), `ccode.py` (C) and `aseba.py` (Thymio) as well.

## A 3D environment

Subclass `Environment3D` from `pybotevolver.sim.sim3d`. It sets up the ceiling and
obstacles and offers `place_obstacles` and `place_robots`:

```python
from pybotevolver.sim.sim3d import Environment3D

@register("environment")
class HoverEnvironment(Environment3D):
    """Robots must hover near a beacon at a random height."""

    def __init__(self, world, args):
        super().__init__(world, args)                  # ceiling, num_obstacles, ...
        world.boundary = args.float("boundary", 3.0)

    def setup(self):
        super().setup()
        w = self.world
        h = 0.5 + w.per_world_uniform(1)[:, 0] * (w.ceiling - 1.0)
        w.add_nests(np.zeros((1, 2)), 0.3, z=h[:, None])   # the beacon, seen by NestSensor
        self.place_robots((0.0, 0.0), spread=1.5, zmin=0.3, zmax=0.6)
```

## Speeding up a component

Most components are fast enough with NumPy. If a profile shows yours is the bottleneck,
write the inner loop as a plain Python function over all worlds and robots, and compile
it with Numba as the built-in kernels in `pybotevolver/sim/kernels.py` do:

```python
from pybotevolver.sim.kernels import _maybe_jit

def _my_loop_py(pos, out):
    for e in range(pos.shape[0]):
        for n in range(pos.shape[1]):
            out[e, n] = ...

my_loop = _maybe_jit(_my_loop_py)    # compiled once and cached
```

For random numbers in a compiled loop, pass it `world.noise` and use `random(noise)`, `normal_pair(noise)` and
`permutation(noise, n)` from the same module. `np.random` in a compiled loop is shared by all simulators, so they would change
each other's results.

## Testing your component

Build a simulator directly and check the arrays:

```python
import numpy as np
from pybotevolver import load_config, make_simulator
sim = make_simulator(load_config("examples/custom_task.conf"), seed=[1, 2])
sim.set_genomes(np.zeros(sim.genome_length))       # any weights will do
sim.step()
print(sim.robot.sensors[0].readings)
```

In [Python experiments](python-api.md#write-an-experiment-in-python) a registered class needs no plugin file:
`pb.Experiment(..., evaluation=GoToCentreEvaluationFunction)`.

`pybotevolver view my.conf` before evolving shows the environment with a random controller.
