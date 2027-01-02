# Python API

Everything the command line does is available from Python, for scripts, parameter sweeps and notebooks.

```python
import pybotevolver as pb

result = pb.train("examples/go_to_nest.yaml", generations=20)
print(result.evaluate(episodes=100).mean())
```

The names follow the libraries you may know: `train` and `evaluate`, `ask` and `tell` as in evolution strategies
libraries, `reset`, `step` and `num_envs` as in [Gymnasium](https://gymnasium.farama.org). If you have code for version
0.1, see [Moving from 0.1 to 0.2](migration.md).

## Write an experiment in Python

```python
experiment = pb.Experiment(
    robot=pb.Thymio2(num_robots=4, sensors=[
        pb.ThymioProximity(),
        pb.RobotSensor(range=1, num_sensors=4),
    ]),
    environment=pb.Scattered(width=2, height=2, arena=True, steps=300),
    evaluation=pb.Aggregation(distance=1),
    population=pb.MuLambda(size=40, episodes=3),
)
```

* Every [component](reference/robots.md) of an experiment file is in `pybotevolver`, and its settings have the names of the
  reference pages. Names can lose their ending: `pb.Aggregation` is `AggregationEvaluationFunction`. Where two
  components would share a short name, Python says which long names to choose from.
* A setting that does not exist is an error, with a suggestion:
  `Thymio2Robot has no setting 'num_robot'. Did you mean num_robots?`
* Sensors and motors get the ids 1, 2, 3... A robot without `actuators` gets the motors of its kind.
* Without `network` or `controller` the robots have a CTRNN that is connected to all sensors and motors.
* Your own classes work too, after `@pb.register("evaluation")`: `evaluation=MyScore`. See [Extending the simulator](extending.md).
* An `Experiment` is a `Config`, as `load_config` returns. `print(experiment.to_conf())` shows the experiment file, and
  `experiment.save("my.conf")` writes it.

## Load and change an experiment

```python
cfg = pb.load_config("examples/forage.conf")                       # .conf, .yaml or .json
cfg = pb.load_config("examples/forage.conf", "--population +generations=20")  # with overrides
cfg = pb.load_config("runs/forage")                                # the trained experiment in a results folder

cfg["--population"].set("size", 50)          # change one value
cfg["--output"] = "runs/forage_small"        # replace a whole section
print(cfg["--environment"].int("steps"))     # read values: str, int, float, bool, floats, sub
bigger = cfg.copy()                          # change it without changing the original
```

`config_from_dict` builds an experiment from a dictionary with the structure of a [YAML file](experiment-files.md#the-yaml-format).

## Train

```python
result = pb.train(cfg)                                       # evolution, or deep RL if there is an --rl section
result = pb.train(cfg, generations=50, size=60, seed=3)      # change settings of --population or --rl
result = pb.train(cfg, method="rl", timesteps=200_000)       # deep RL for an experiment written for evolution
```

| Argument | Meaning |
|---|---|
| `output` | A folder for the results. Without it, and without an `--output` section, nothing is kept after the program. |
| `seed` | Replaces `--random-seed` |
| `callback` | A function that is called with the result so far after every generation or episode. Training stops when it returns `False`. |
| `method` | `"evolution"` or `"rl"` |
| `quiet` | Hides the progress |
| others | Settings of `--population` (`size`, `episodes`, `generations`...) or `--rl` (`timesteps`, `num_envs`, `algorithm`...) |

`train` does not change `cfg`. It returns a `TrainingResult`:

| | |
|---|---|
| `evaluate(episodes=100, seed=0)` | The fitness in new trials, as an array |
| `plot()` | The learning curve (Matplotlib axes) |
| `save(folder)` | Saves everything. `load_config(folder)` and `pybotevolver view folder` open it again. |
| `experiment` | The experiment with the trained controller |
| `best_genome`, `best_fitness` | The best network weights of the last generation (evolution) |
| `population` | The last population (evolution). `population.map` is the [map](diversity.md) of MAP-Elites. |
| `model`, `policies` | The trained Stable-Baselines3 model or `MultiGroupPPO`, and the files of the policies (deep RL) |
| `history` | A dict for each generation or episode: `iteration`, `steps`, `seconds`, `score`, `mean`, `low`, `high` |

Stop when the swarm is good enough:

```python
result = pb.train(cfg, generations=500, callback=lambda r: r.history[-1]["mean"] < 5)
```

## Test a controller

```python
scores = result.evaluate(episodes=200)                       # right after training
scores = pb.evaluate(pb.load_config("runs/forage"), episodes=200)      # later, from the folder
print(scores.mean(), scores.std())                           # one fitness for each trial

early = pb.best_genome(pb.load_config("runs/forage"), generation=5)    # from an earlier generation
```

The layouts depend only on `seed`, so two controllers that are tested with the same seed face the same trials.
`evolved_networks(cfg)` gives the neurons and connections of a network evolved with [NEAT](cmaes-neat.md#neat); each has a
`plot()`.

## Run a simulation step by step

```python
sim = pb.make_simulator(cfg, seed=[1, 2, 3], genome=result.best_genome)   # three worlds, side by side
w = sim.world
for t in range(sim.steps):
    sim.step()
    # w.robot_pos: (worlds, robots, 2) x, y    w.robot_ori: headings
    # w.robot_z: heights (3D)                  w.carrying: prey index or -1
    # w.prey_pos, w.prey_active, w.stats["foraged"], w.collided, ...
print(w.stats["foraged"])

sim.reset()             # a new trial in every world, in new layouts
sim.reset(seed=4)       # in the layouts of this seed
```

The simulator always runs a *batch* of worlds: the first axis of every array is the world. `seed=[1, 2, 3]` has one
seed for each world, and `make_simulator(cfg, seed=1, num_envs=64)` makes 64 worlds from one seed. To compare genomes,
give one to each world: `sim.set_genomes(genomes)` with shape `(worlds, genome_length)`.

The same seed always repeats the same run, also with other simulators running in between.

To measure the fitness, attach an evaluation function:

```python
from pybotevolver.evolution.evaluation import create_evaluation
evaluation = create_evaluation(sim, cfg["--evaluation"])
sim.add_callback(evaluation)
sim.run()
print(evaluation.fitness())     # one value per world
```

To let robots fail during the simulation, and to test a controller with more and more failures, see
[Robot failures](failures.md#from-python).

## Use the evolution algorithms by themselves

A population has `ask`, which gives the genomes to test, and `tell`, which takes their scores (higher is better):

```python
import numpy as np

es = pb.CMAES(genome_length=8, size=16, seed=1)
for _ in range(80):
    x = es.ask()                                # (size, genes)
    es.tell(-((x - 1) ** 2).sum(axis=1))        # one score per genome
print(es.best_genome, es.best_fitness)
```

`MuLambda`, `MuPlusLambda` and `SimpleGA` work in the same way. So do `MapElites` and `NoveltySearch`, whose `tell` also
needs the behaviour of every genome, an array `(size, values)` with numbers from 0 to 1. NEAT changes the shape of a network, so
it needs an experiment.

## Use your own deep RL code

`import pybotevolver.rl` adds tasks to Gymnasium. See [Deep reinforcement learning](rl.md#from-python).

```python
import gymnasium as gym
import pybotevolver.rl

env = gym.make("pybotevolver/Phototaxis-v0")
many = gym.make_vec("pybotevolver/Aggregation-v0", num_envs=64)     # 64 worlds, simulated together
```

## Replay in a window or to a file

```python
from pybotevolver.viewer import view
sim = pb.make_simulator(cfg, seed=7, genome=result.best_genome)
view(sim, save="replay.gif", steps_per_frame=4)   # follow=1.5 keeps the camera on the swarm
```

## Parameter sweeps

```python
for n in (3, 5, 8):
    cfg = pb.load_config("examples/forage.conf", f"--robots +num_robots={n}")
    pb.train(cfg, output=f"runs/forage_{n}robots", quiet=True)
```

To repeat each setting with several seeds and get charts and statistics, use [`compare`](comparison.md#from-python).

## Windows and the `spawn` start method

On Windows, worker processes are started with `spawn`, which re-imports your script. Put the code of a script that
trains inside a main guard:

```python
if __name__ == "__main__":
    pb.train("examples/forage.conf")
```

In a Jupyter notebook on Windows, use the sequential executor:
`cfg["--executor"] = "classname=SequentialTaskExecutor"`.
