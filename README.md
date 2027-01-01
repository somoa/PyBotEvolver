# PyBotEvolver

A Python port of [JBotEvolver](https://github.com/BioMachinesLab/jbotevolver), the Java
framework for evolving neural controllers for swarms of robots. It keeps the same
experiment files, component names and output folder layout. It runs faster than the
Java version because it simulates many worlds at once and evaluates them on all cores.

**Try it in your browser:** the Colab notebooks in [`notebooks/`](notebooks) walk through
evolving a robot that drives to a light
([`phototaxis_evolution_colab.ipynb`](notebooks/phototaxis_evolution_colab.ipynb)) and training
the same robot with deep reinforcement learning
([`phototaxis_rl_colab.ipynb`](notebooks/phototaxis_rl_colab.ipynb)), finding many different
solutions with novelty search and MAP-Elites ([`diversity_colab.ipynb`](notebooks/diversity_colab.ipynb)),
and evolving the shape of the network too with NEAT ([`cmaes_neat_colab.ipynb`](notebooks/cmaes_neat_colab.ipynb)).
Another [compares evolution and deep RL](notebooks/comparison_colab.ipynb) with repeated runs and statistics.
Four more are about swarms: [flocking](notebooks/flocking_colab.ipynb),
[dispersion](notebooks/dispersion_colab.ipynb),
[collective transport](notebooks/collective_transport_colab.ipynb) and
[predator-prey](notebooks/predator_prey_colab.ipynb).
One more [breaks robots](notebooks/failures_colab.ipynb) halfway through a task to see how the rest cope.

**Or run the web app:** `pybotevolver web` opens the Swarm Lab, a page where you choose a swarm
task, train it with evolution or deep reinforcement learning, and watch the robots learn. No
programming needed. See [`docs/web.md`](docs/web.md).

**Or program in a notebook:** `pybotevolver studio` opens the Swarm Studio, where you write Python and
see the robots beside your code. It has short examples for programming robots, using the simulator and
extending it. See [`docs/studio.md`](docs/studio.md).

**Documentation:** the full user manual is in [`docs/`](docs/index.md): installation, a
step-by-step tutorial, the experiment file format, every component and parameter, 3D
worlds, the Python API and how to add your own tasks.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[viewer,yaml,dev]"
```

Needs Python 3.9 or later, NumPy and Numba. Matplotlib is only needed for the viewer and
PyYAML only for `.yaml` experiments.

## Usage

```bash
pybotevolver evolve examples/forage.conf --output runs/forage
pybotevolver view runs/forage                 # replay the best controller so far
pybotevolver view runs/forage --save forage.gif
pybotevolver posteval runs/forage --samples 100
pybotevolver failures runs/forage             # how well the swarm copes when robots break down
pybotevolver map runs/detour                  # different solutions of a MAP-Elites run
pybotevolver network runs/neat                # draw a network evolved with NEAT
pybotevolver info examples/forage.conf        # sensors, actuators, genome length
pybotevolver bench examples/forage.conf       # simulation speed on one core
pybotevolver convert examples/forage.conf forage.yaml
pybotevolver export runs/thymio_explore       # a program for a real Thymio II or e-puck2
```

Any subcommand accepts `--set "--section key=value"` to override part of the experiment, for
example `--set "--population +generations=200"`. To resume a run, evolve its
`_restartevolution.conf`.

From Python:

```python
import pybotevolver as pb

result = pb.train("examples/go_to_nest.yaml", generations=20)   # an experiment file...
print(result.evaluate(episodes=50).mean())

experiment = pb.Experiment(                                       # ...or one written in Python
    robot=pb.Thymio2(num_robots=4, sensors=[pb.ThymioProximity(), pb.RobotSensor(range=1, num_sensors=4)]),
    environment=pb.Scattered(width=2, height=2, arena=True, steps=300),
    evaluation=pb.Aggregation(distance=1),
)
result = pb.train(experiment, generations=20, size=40)
result.save("runs/aggregation")
```

See [`docs/python-api.md`](docs/python-api.md). Code for version 0.1 needs small changes, listed in
[`docs/migration.md`](docs/migration.md). Experiment files and results of version 0.1 still open.

## Experiment files

Legacy JBotEvolver `.conf` files load unchanged, including the `+key=value` prepend
syntax, nested parentheses, `--random-seed` and old class names such as
`simulation.robot.sensors.SimpleNestSensor` or `MulitlayerPerceptron`. The same
experiment can be written in YAML (see `examples/go_to_nest.yaml`).

Output folders follow the Java layout: `_arguments.conf`, `_fitness.log`,
`_showbest_current.conf`, `_restartevolution.conf`, `show_best/` and `populations/`
(populations are stored as `.npz`).

## What is included

| Kind | Components |
|---|---|
| Robots | DifferentialDriveRobot, Thymio2Robot, EPuck2Robot, KilobotRobot, MultirotorRobot, CrazyflieRobot |
| Sensors | Nest, TeamNest, Prey, Robot, Light, RobotRGBColor, WallRay, PreyCarried, InNest, Compass, Position, NearRobot, DoubleParameter, ThymioProximity, ThymioGround, EPuckProximity, EPuckDistance, EPuckLight, KilobotLight, KilobotNeighbor, CrazyflieRanger, CrazyflieVelocity, RobotHeading, TeamRobot |
| Actuators | TwoWheel, PreyPicker, RobotColor, RobotRGBColor, KilobotMotor, KilobotMessage |
| Networks | CTRNNMultilayer, MultilayerPerceptron, Perceptron, GraphNetwork (any shape) |
| Controllers | NeuralNetwork, Policy (a different policy per group of robots), Dummy, RandomRobot |
| Policies | Network (evolved), SB3 and Torch (trained with RL), Constant, Random |
| Environments | Empty, Scattered, RoundForage, TwoNestForage, GroupedPrey, DoubleLightPole, Phototaxis, CollectiveTransport, PredatorPrey, plus walls or a walled arena for any of them |
| Evaluation | Foraging, SimpleForaging, StayAtDistanceToNest, PreyAggregation, TwoNestForaging, Phototaxis, Photophobia, Aggregation, Coverage, Exploration, GuidedForaging, Flocking, Dispersion, CollectiveTransport, Hunting, Evasion |
| Evolution | Generational with MuLambda, MuPlusLambda, SimpleGA, CMAES, NEAT, NoveltySearch and MapElites populations, increasing samples and steps |
| Executors | Sequential, Parallel (multiprocessing; `Conillon` configs map here) |

Not ported: aquatic drones, Raspberry Pi hardware code, Blender export, the
configuration GUI and co-evolution.

## 3D worlds

A 3D environment turns the arena into a volume with a floor, a ceiling and a
cylindrical boundary. It can also hold spherical obstacles. Robots fly with
`MultirotorRobot`, or with `CrazyflieRobot`, which has the flight dynamics of a real
Crazyflie 2.1, and `MultirotorActuator` gives the network three outputs: forward
speed, yaw rate and climb rate. The cone sensors (`NestSensor`, `PreySensor`,
`RobotSensor`, `LightTypeSensor` and the new `ObstacleSensor`) become 3D cones. Each
azimuth gets one cone per entry of `elevations=(-50,0,50)`. `AltitudeSensor` reports how
close the robot is to the floor and the ceiling. Touching an obstacle, the floor, the
ceiling or another robot counts as a collision.

| Environment | Task | Example |
|---|---|---|
| `AerialForageEnvironment` | Collect prey floating in the air and release them inside a nest sphere (`ForagingEvaluationFunction`) | `examples/aerial_forage.conf` |
| `Navigation3DEnvironment` | Cross a field of floating obstacles to a target sphere at a random height (`Navigation3DEvaluationFunction`) | `examples/navigation3d.conf` |

Both share `ceiling`, `num_obstacles`, `obstacle_radius` and `obstacle_max_radius`.
`pybotevolver view` draws 3D runs in a rotating 3D view.

In a check run on the 8-core laptop, the aerial foraging swarm went from 0.8 prey in
generation 0 to 9 prey by generation 50, at about 4 s per generation. The navigation
robots learned to reach the target within 40 generations, at about 2.5 s per generation.

## Deep reinforcement learning

Controllers can also be trained with deep reinforcement learning, with any experiment's
fitness function as the reward. Robots can be split into groups that each learn their own
controller (heterogeneous swarms). See [`docs/rl.md`](docs/rl.md) and the Colab notebook
[`notebooks/phototaxis_rl_colab.ipynb`](notebooks/phototaxis_rl_colab.ipynb).

```bash
pip install -e ".[rl]"            # Gymnasium, Stable-Baselines3, PyTorch, PettingZoo
pybotevolver train-rl examples/phototaxis_rl.conf
pybotevolver view runs/phototaxis_rl
pybotevolver train-rl examples/heterogeneous_rl.conf   # two groups learning at once
```

| Class | Use |
|---|---|
| `pybotevolver.rl.RobotVecEnv` | Stable-Baselines3 vectorized environment: every robot of every world is one environment |
| `pybotevolver.rl.RobotEnv` | `gymnasium.Env` with one world |
| `pybotevolver.rl.RobotVectorEnv` | Gymnasium `VectorEnv`: many worlds simulated together |
| `gymnasium.make("pybotevolver/Phototaxis-v0")` | A ready-made task (also `Aggregation-v0` and `Foraging-v0`), after `import pybotevolver.rl` |
| `pybotevolver.rl.RobotParallelEnv` | PettingZoo `ParallelEnv`, one agent per robot |
| `pybotevolver.rl.MultiGroupPPO` | Trains several groups of robots at the same time |
| `pybotevolver.train` | Trains from the `--rl` section of an experiment (also `pybotevolver train-rl`) |

## Robot failures

`--failures robots=2, sensors=1` makes two robots stop and another one lose its sensors in the middle of every
trial, and `pybotevolver failures` measures how much of its score a trained swarm keeps as more of them
fail. See [`docs/failures.md`](docs/failures.md).

## Comparing methods

`pybotevolver compare` trains each method many times, tests every result on the same new layouts, and writes a
report with charts (PNG and PDF), tables (CSV and LaTeX) and statistics. See [`docs/comparison.md`](docs/comparison.md).

```bash
pybotevolver compare "Evolution=examples/phototaxis.conf" "Deep RL=examples/phototaxis_rl.conf" \
    --runs 10 --experience 400000 --output runs/light_comparison
```

## Real robots

Controllers trained for the Thymio II or the e-puck2 can be exported as programs for the real robot,
and `--variation level=1` trains them with small random flaws in sensors and motors so that they cope
with the real world. The programs have not been tried on physical robots yet. See
[`docs/real-robots.md`](docs/real-robots.md).

```bash
pybotevolver evolve examples/thymio_explore.conf
pybotevolver export runs/thymio_explore       # open the .aesl file in Aseba Studio
```

## How it is fast

* **Batched worlds.** The simulator state is a set of arrays shaped
  `(worlds, robots, ...)`. One simulator steps every individual and sample of a batch together.
* **Compiled kernels.** Sensors, collisions, motion, prey picking and the neural networks
  run in Numba loops. Set `PYBOTEVOLVER_NO_NUMBA=1` to use the pure NumPy fallbacks.
* **Parallel evaluation.** The Parallel executor splits batches across processes (fork on
  macOS and Linux, warmed up once so the kernels are compiled only once).
* **Common random numbers.** Every individual of a generation sees the same sample seeds,
  as in JBotEvolver, which also makes runs reproducible for a given `--random-seed`.

On an 8-core Intel i9 laptop, the `forage` experiment from JBotEvolver's examples
(100 individuals × 5 samples × 1000 steps per generation) takes about 0.9 s per
generation, against about 2.9 s for the Java version with its parallel executor.

## Matching the Java results

JBotSim computes distances and sigmoids with jafama's fast approximations
(`sqrtQuick`, `expQuick`). Add `--simulator java_math=1` to reproduce them bit for bit.
With it, sensor readings and network outputs match a trace of the Java simulator exactly.
Controllers evolved in Java also score the same when post-evaluated here:

| Controller evolved by JBotEvolver | Java | PyBotEvolver, `java_math=1` |
|---|---|---|
| gotoNest | 712.9 | 708.2 |
| forage | 3.24 | 3.38 |

`java_math=1` costs about half the speed, so it is off by default. Evolved behaviour
is the same either way.

Remaining differences from Java:

* Robot–robot collisions are resolved for all robots at once instead of one by one.
* `cosQuick` is not emulated.
* The CTRNN keeps Java's habit of accumulating outputs across steps; `reset_outputs=1`
  turns it off.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The suite includes a regression test that post-evaluates a controller evolved by
JBotEvolver and checks that its score matches the Java one.
