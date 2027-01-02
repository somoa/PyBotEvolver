# Moving from 0.1 to 0.2

Version 0.2 replaces the Python functions of version 0.1 with names and calls that follow today's common libraries, mainly
Gymnasium and Stable-Baselines3.

* **Experiment files, results folders and the command line still work.** Old setting names are translated when a file is read,
  also those of JBotEvolver. New files are saved with the new names.
* **Python code must be changed.** An old call is an error, and most of them say what to use now. The tables below have them all.
* **The random noise of a seed is new.** The same seed gives the same layouts and first genomes as before, but other noise
  on the wheels, sensors and picking up of prey. So the same run again gives a slightly different result than in version 0.1, no
  better or worse on average. Saved controllers and populations still open and work. In return, simulators that run at the same
  time no longer change each other's noise: each one repeats exactly for its seed.

## Functions

| Version 0.1 | Version 0.2 |
|---|---|
| `population = evolve(cfg)` | `result = train(cfg)`. The population is `result.population`, the best genome `result.best_genome`. |
| `train_rl(cfg, output=...)["policies"]` | `train(cfg, output=...).policies`. For an experiment without an `--rl` section, `train(cfg, method="rl")`. |
| `best_genome(load_config("runs/x/_showbest_current.conf"))` | `train(cfg).best_genome`, or later `best_genome(load_config("runs/x"))` |
| `evaluate(cfg, genome, samples=100)`, `post_evaluate` | `evaluate(cfg, genome, episodes=100)`, or `result.evaluate(episodes=100)` |
| `make_simulator(cfg, seeds=[1, 2])` | `make_simulator(cfg, seed=[1, 2])`, or `make_simulator(cfg, seed=1, num_envs=2)` |
| `failure_test(..., samples=100)`, `compare(..., samples=100)` | `episodes=100` |
| `viewer.view3d(sim)` | `viewer.view(sim)`, for 2D and 3D |

## The world and your own components

| Version 0.1 | Version 0.2 |
|---|---|
| `world.E`, `world.N`, `world.P` | `world.num_envs`, `world.num_robots`, `world.num_prey` |
| `self.fitness += ...` in an evaluation function | `self.total += ...` |
| `def get_fitness(self)` | `def fitness(self)` |
| `def get_robot_fitness(self)`, `self.robot_fitness` | `def robot_fitness(self)`, `self.robot_total` |
| `def get_behaviour(self)` | `def behaviour(self)` |
| `args.int("numberofthings")` in your component | Still works for names of yours. For a setting in the [table below](#settings), read the new name. |

## Deep reinforcement learning

| Version 0.1 | Version 0.2 |
|---|---|
| `RobotVecEnv(cfg, worlds=32)` | `RobotVecEnv(cfg, num_worlds=32)`. Its `num_envs` is the number of robots that learn in all worlds, as Stable-Baselines3 wants. |
| `RobotSimulation(cfg, worlds=32)` | `RobotSimulation(cfg, num_envs=32)` |
| `observations = simulation.reset()` | `observations, infos = simulation.reset()` |
| `simulation.observation_space`, `action_space` | `single_observation_space`, `single_action_space` |
| | New: `RobotVectorEnv`, `gymnasium.make`, `gymnasium.make_vec` and `render_mode="rgb_array"` |

`RobotSimulation.step` now returns `observations, rewards, terminations, truncations, infos`.

## Settings

Settings are now written with underscores: `numberOfRobots` is `num_robots` and `hiddenNodes` is `hidden_nodes`. Files with the
old names still open, in any mixture of upper and lower case. In Python, `cfg["--robots"].set("numberofrobots", 5)` also still
works. These changed more than their underscores:

| Old name | New name |
|---|---|
| `numberOfRobots` | `num_robots` |
| `numberOfPreys` | `num_prey` |
| `numberOfRays` | `num_rays` |
| `numberSensors` | `num_sensors` |
| `numberOfObstacles` | `num_obstacles` |
| `numberOfColors` | `num_colors` |
| `samples` (in `--population`) | `episodes` |
| `startSamples` | `start_episodes` |
| `endSamples` | `end_episodes` |
| `samplesPerGeneration` | `episodes_per_generation` |
| `increaseSamplesPerIndividual` | `increase_episodes_per_individual` |
| `worlds` (in `--rl`) | `num_envs` |
| `numberOfGenerationsAboveFitnessThresholdRequired` | `threshold_generations` |
| `densityOfPreys` | `prey_density` |
| `densityOfFood` | `food_density` |
| `ignoreRobotToRobotCollisions` | `ignore_robot_collisions` |
| `supressMessages` | `suppress_messages` |
