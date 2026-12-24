# Python API

Everything the command line does is available from Python, for scripts, parameter sweeps
and notebooks.

```python
from pybotevolver import load_config, evolve, best_genome, post_evaluate, make_simulator
```

## Load and change an experiment

```python
cfg = load_config("examples/forage.conf")                       # .conf, .yaml or .json
cfg = load_config("examples/forage.conf", "--population +generations=20")  # with overrides

cfg["--population"].set("size", 50)          # change one value
cfg["--output"] = "runs/forage_small"        # replace a whole section
print(cfg["--environment"].int("steps"))     # read values: str, int, float, bool, floats, sub
print(cfg.to_conf())                         # back to .conf text
cfg.save("my_experiment.conf")
```

You can also build an experiment from a dictionary with the same structure as YAML:

```python
from pybotevolver import config_from_dict
cfg = config_from_dict({
    "robots": {"classname": "DifferentialDriveRobot", "x": 1, "y": 1,
               "sensors": {"NestSensor_1": {"classname": "NestSensor", "range": 2, "numbersensors": 4, "id": 1}},
               "actuators": {"TwoWheelActuator_1": {"classname": "TwoWheelActuator", "id": 1}}},
    "environment": {"classname": "RoundForageEnvironment", "numberofpreys": 0, "steps": 500},
    "evaluation": {"classname": "StayAtDistanceToNestEvaluationFunction", "distance": 0.5},
    "population": {"size": 50, "samples": 3, "generations": 20},
})
```

## Evolve

```python
pop = evolve(cfg)                  # returns the final population
print(pop.best_fitness)
best = pop.best_genome             # numpy array
```

`evolve(cfg, quiet=True)` hides the per-generation output. If `--output` is set, results
are saved as with the command line.

## Use a saved result

```python
cfg = load_config("runs/forage/_showbest_current.conf")
g = best_genome(cfg)                      # best genome of the last generation
g50 = best_genome(cfg, generation=50)

scores = post_evaluate(cfg, g, samples=200)   # one fitness per sample
print(scores.mean(), scores.std())
```

`evolved_networks(cfg)` gives the neurons and connections of a network evolved with
[NEAT](cmaes-neat.md#neat); each has a `plot()`.

## Run a simulation step by step

```python
sim = make_simulator(cfg, seeds=[1, 2, 3], genome=g)   # three worlds, side by side
w = sim.world
for t in range(sim.steps):
    sim.step()
    # w.robot_pos: (worlds, robots, 2) x, y    w.robot_ori: headings
    # w.robot_z: heights (3D)                  w.carrying: prey index or -1
    # w.prey_pos, w.prey_active, w.stats["foraged"], w.collided, ...
print(w.stats["foraged"])
```

The simulator always runs a *batch* of worlds: every array's first axis is the world.
Each seed gives one world. To compare genomes, pass one genome per world:
`sim.set_genomes(genomes)` with shape `(worlds, genome_length)`.

To record a fitness, attach an evaluation function:

```python
from pybotevolver.evolution.evaluation import create_evaluation
ev = create_evaluation(sim, cfg["--evaluation"])
sim.add_callback(ev)
sim.run()
print(ev.get_fitness())     # one value per world
```

To let robots fail during the simulation, and to test a controller with more and more failures, see
[Robot failures](failures.md#from-python).

## Replay in a window or to a file

```python
from pybotevolver.viewer import view
sim = make_simulator(cfg, seeds=[7], genome=g)
view(sim, save="replay.gif", steps_per_frame=4)   # follow=1.5 keeps the camera on the swarm
```

## Parameter sweeps

```python
for n in (3, 5, 8):
    cfg = load_config("examples/forage.conf", f"--robots +numberofrobots={n}")
    cfg["--output"] = f"runs/forage_{n}robots"
    evolve(cfg, quiet=True)
```

To repeat each setting with several seeds and get charts and statistics, use [`compare`](comparison.md#from-python).

## Windows and the `spawn` start method

On Windows, worker processes are started with `spawn`, which re-imports your script. Put
the code of a script that evolves inside a main guard:

```python
if __name__ == "__main__":
    evolve(load_config("examples/forage.conf"))
```

In a Jupyter notebook on Windows, use the sequential executor:
`cfg["--executor"] = "classname=SequentialTaskExecutor"`.
