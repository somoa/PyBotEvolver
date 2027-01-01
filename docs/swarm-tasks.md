# Swarm tasks

Four classic tasks of swarm robotics come ready to run. In all of them the robots share one
controller and only sense what is around them, so whatever they achieve together comes from simple
rules that every robot follows on its own.

| Task | The swarm has to | Experiment | Notebook |
|---|---|---|---|
| Flocking | Agree on a direction and travel together | `examples/flocking.conf` | [Open in Colab](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/flocking_colab.ipynb) |
| Dispersion | Spread out, but stay close enough to talk to each other | `examples/dispersion.conf` | [Open in Colab](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/dispersion_colab.ipynb) |
| Collective transport | Push an object that is too heavy for one or two robots into a target zone | `examples/collective_transport.conf` | [Open in Colab](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/collective_transport_colab.ipynb) |
| Predator-prey | Hunt prey that are as fast as the predators, two predators per catch | `examples/predator_prey.conf` | [Open in Colab](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/predator_prey_colab.ipynb) |

```bash
pybotevolver evolve examples/flocking.conf
pybotevolver view runs/flocking
```

Each takes a few minutes to evolve. The notebooks explain the fitness functions, measure what the
swarm does and suggest experiments.

## Building blocks

* **Flocking**: `ScatteredEnvironment` with `start_radius`, [`RobotHeadingSensor`](reference/sensors.md#other-sensors)
  to sense where the neighbours are going, and `FlockingEvaluationFunction`.
* **Dispersion**: `ScatteredEnvironment` with `start_radius`, and `DispersionEvaluationFunction`. Its
  `link` makes the swarm stay connected. `CoverageEvaluationFunction` is another way to score
  dispersion, by the floor that the robots watch.
* **Collective transport**: [`CollectiveTransportEnvironment`](reference/environments.md#collectivetransportenvironment)
  and `CollectiveTransportEvaluationFunction`.
* **Predator-prey**: [`PredatorPreyEnvironment`](reference/environments.md#predatorpreyenvironment), one
  `TeamRobotSensor` for each side, `HuntingEvaluationFunction` and `EvasionEvaluationFunction`.

All the fitness functions are described in the [reference](reference/evaluation.md). They also work as
rewards for [deep reinforcement learning](rl.md).

## When robots break down

`pybotevolver failures runs/flocking` measures how much of its score a swarm keeps when some of its robots
stop or go blind. See [Robot failures](failures.md).

## Predators and prey that both learn

Evolution improves one genome with one fitness function, so it can train the predators against prey
that follow a rule (`prey_behaviour=flee`), but not two sides with opposite goals. Deep reinforcement
learning can, with one [group of robots](rl.md) for each side:

```bash
pybotevolver train-rl examples/predator_prey_rl.conf
pybotevolver view runs/predator_prey_rl
```
