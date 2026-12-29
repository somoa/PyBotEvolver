# PyBotEvolver user manual

PyBotEvolver is a simulator for **evolutionary swarm robotics**. You describe a task:
which robots there are, what they sense, what they can do, the world they live in and
how their behaviour is scored. PyBotEvolver then evolves the weights of a neural
network controller that solves it. It is a Python port of the Java framework
JBotEvolver and reads the same experiment files.

```text
experiment file ──► simulator (robots, sensors, actuators, environment)
                       ▲                  │
                       │ genomes          │ fitness
                       │                  ▼
                    evolution (population, executor) ──► output folder ──► viewer, post-evaluation
```

## What you can do with it

* Evolve controllers for swarms of ground robots (two-wheeled, Thymio II, e-puck2 or Kilobot) or flying
  robots in 3D, including the Crazyflie 2.1 with its flight dynamics.
* Use the built-in tasks: foraging, going to a nest, aggregation, flocking, dispersion,
  collective transport, predator-prey, two-team foraging, light poles, walled arenas, aerial foraging and 3D obstacle navigation.
* Watch evolved controllers in an animated 2D or 3D replay, or save the replay as a GIF or MP4.
* Measure how good a controller is on hundreds of new random environments (post-evaluation).
* Let robots or their sensors fail in the middle of a trial, to measure how well a swarm copes.
* Train controllers with deep reinforcement learning (PPO, SAC... via Stable-Baselines3),
  including heterogeneous swarms where groups of robots learn different controllers.
* Evolve with CMA-ES, or evolve the shape of the network as well with NEAT.
* Find many different solutions to one task with novelty search and MAP-Elites.
* Compare evolution and deep RL fairly, with repeated runs, charts and statistics for a report.
* Export a trained controller to a real Thymio II or e-puck2, and train it with small random flaws
  so that it copes with the real world.
* Add your own sensors, actuators, environments and fitness functions in a few lines of Python.

## How this manual is organised

| If you want to... | Read |
|---|---|
| Install it | [Installation](installation.md) |
| Learn by doing, step by step | [Tutorial: your first evolution](tutorial.md) |
| Understand the experiment file format | [Experiment files](experiment-files.md) |
| Run, resume, replay and measure experiments | [Running experiments](running.md) |
| Train and watch swarms in the browser, without programming | [Web app](web.md) |
| Program swarms in a notebook, with tools that write starter code | [Notebooks](studio.md) |
| Study flocking, dispersion, collective transport or predator-prey | [Swarm tasks](swarm-tasks.md) |
| Test how well a swarm copes when robots break down | [Robot failures](failures.md) |
| Use flying robots and 3D worlds | [3D worlds](3d.md) |
| Train controllers with deep reinforcement learning, or give groups of robots different controllers | [Deep reinforcement learning](rl.md) |
| Evolve better with CMA-ES, or evolve the shape of the network with NEAT | [CMA-ES and NEAT](cmaes-neat.md) |
| Find several different solutions to one task | [Novelty search and MAP-Elites](diversity.md) |
| Find out which method is really better, with charts and statistics | [Comparing methods](comparison.md) |
| Run a trained controller on a real Thymio II or e-puck2 | [Real robots](real-robots.md) |
| Script experiments from Python or a notebook | [Python API](python-api.md) |
| Move an existing JBotEvolver experiment over | [Coming from JBotEvolver](jbotevolver.md) |
| Write a new sensor, environment or fitness function | [Extending the simulator](extending.md) |
| Look up every component and parameter | The **Reference** pages |
| Fix a problem | [Troubleshooting](troubleshooting.md) |

## Key ideas in one minute

* **Experiment file.** A `.conf` (JBotEvolver syntax) or `.yaml` file with sections such
  as `--robots`, `--environment`, `--evaluation` and `--population`.
* **Genome.** A list of numbers, the weights of the neural network that every robot of
  the swarm runs (all robots share the same controller).
* **Sample.** One run of the simulation from a random starting configuration. Each
  genome is tested on several samples, and its fitness is the average.
* **Generation.** All genomes of the population are evaluated, then the best ones are
  copied and mutated to form the next generation.
* **Output folder.** Every generation is saved, so you can stop, resume, replay
  and compare runs.

## Units and conventions

Distances are in metres, angles in degrees in experiment files, and one simulation step
lasts 0.1 s by default. The origin is the centre of the arena, x points right and y up.
In 3D worlds z is the height above the floor.
