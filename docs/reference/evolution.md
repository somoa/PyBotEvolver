# Evolution, populations and executors

## Populations (`--population`)

```text
--population classname=MuLambdaPopulation, size=100, episodes=5, generations=100, mutation_rate=0.1
```

### Common keys

| Key | Default | Meaning |
|---|---|---|
| `size` | 100 | Genomes per generation |
| `episodes` | 5 | Random trials (samples) each genome is tested on. The fitness is the average. |
| `generations` | 100 | Number of generations to run |
| `mutation_rate` | 0.1 | Probability that each gene is mutated (a normal random change with standard deviation 1) |
| `increase_episodes_per_individual` | off | Start with `start_episodes` samples and add `episodes_per_generation` each generation, up to `end_episodes` |
| `increase_steps_per_run` | off | Start with `start_steps` steps per sample and add `steps_per_generation` each generation, up to `end_steps` |
| `enable_fitness_threshold` | off | Stop early once the best fitness has been at least `fitness_threshold` for `threshold_generations` generations in a row |
| `load` | | Resume from a saved population file (written for you in `_restartevolution.conf`) |

All genomes of a generation are tested on the same samples, so their fitness can be
compared fairly. The samples change every generation.

### MuLambdaPopulation (default)

Each generation the `lambda` best genomes become parents. The `elites` best are copied
unchanged, and the rest of the population are mutated copies of the parents, shared out
evenly among them.

| Key | Default | Meaning |
|---|---|---|
| `lambda` (or `mu`) | 5 | Number of parents |
| `elites` | 5 | Genomes copied unchanged |
| `fixed_initial_population` | off | Start every genome from `initial_weights` instead of random weights |
| `initial_weights` | | Starting genome for `fixed_initial_population` |

### MuPlusLambdaPopulation

Like MuLambda, but all `mu` parents always survive unchanged.

### SimpleGAPopulation

A classic genetic algorithm: tournament selection, uniform crossover and gaussian mutation.

| Key | Default | Meaning |
|---|---|---|
| `elites` | 1 | Best genomes copied unchanged |
| `tournament` | 3 | Tournament size |
| `crossover_rate` | 0.5 | Probability that a child mixes two parents |
| `mutation_sigma` | 1.0 | Standard deviation of mutations |

### CMAESPopulation, NEATPopulation

CMA-ES learns how to mutate, and NEAT evolves the shape of the network too. See
[CMA-ES and NEAT](../cmaes-neat.md).

### NoveltySearchPopulation, MapElitesPopulation

Reward different behaviours as well as high scores, and need a `--behaviour` section. See
[Novelty search and MAP-Elites](../diversity.md).

## Evolution (`--evolution`)

`GenerationalEvolution` (the default, alias `SingleSampleGenerationalEvolution`)
evaluates a generation, logs and saves it, then creates the next one. Key:
`suppress_messages` turns off the per-generation output.

## Executors (`--executor`)

| Executor | Description |
|---|---|
| `ParallelTaskExecutor` | Spreads evaluations over processes. Default number of workers: all CPU cores. Alias `ConillonTaskExecutor`, so JBotEvolver cluster files run locally. |
| `SequentialTaskExecutor` | Everything in the current process. Useful for debugging and in notebooks. |

| Key | Default | Meaning |
|---|---|---|
| `workers` | all cores | Number of processes (ParallelTaskExecutor) |
| `max_batch` | 4096 | Largest number of worlds simulated together in one process |
| `start_method` | fork | How worker processes start: `fork` (fast, macOS and Linux) or `spawn` (used automatically where fork does not exist, such as Windows). The environment variable `PYBOTEVOLVER_START_METHOD` does the same. |

Without an `--executor` section, PyBotEvolver uses `ParallelTaskExecutor` on all cores.
`pybotevolver evolve --workers N` sets the number of processes.
