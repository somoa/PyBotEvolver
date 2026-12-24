# Evolution, populations and executors

## Populations (`--population`)

```text
--population classname=MuLambdaPopulation, size=100, samples=5, generations=100, mutationrate=0.1
```

### Common keys

| Key | Default | Meaning |
|---|---|---|
| `size` | 100 | Genomes per generation |
| `samples` | 5 | Random samples each genome is tested on. The fitness is the average. |
| `generations` | 100 | Number of generations to run |
| `mutationrate` | 0.1 | Probability that each gene is mutated (a normal random change with standard deviation 1) |
| `increasesamplesperindividual` | off | Start with `startsamples` samples and add `samplespergeneration` each generation, up to `endsamples` |
| `increasestepsperrun` | off | Start with `startsteps` steps per sample and add `stepspergeneration` each generation, up to `endsteps` |
| `enablefitnessthreshold` | off | Stop early once the best fitness has been at least `fitnessthreshold` for `numberofgenerationsabovefitnessthresholdrequired` generations in a row |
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
| `fixedinitialpopulation` | off | Start every genome from `initialweights` instead of random weights |
| `initialweights` | | Starting genome for `fixedinitialpopulation` |

### MuPlusLambdaPopulation

Like MuLambda, but all `mu` parents always survive unchanged.

### SimpleGAPopulation

A classic genetic algorithm: tournament selection, uniform crossover and gaussian mutation.

| Key | Default | Meaning |
|---|---|---|
| `elites` | 1 | Best genomes copied unchanged |
| `tournament` | 3 | Tournament size |
| `crossoverrate` | 0.5 | Probability that a child mixes two parents |
| `mutationsigma` | 1.0 | Standard deviation of mutations |

### CMAESPopulation, NEATPopulation

CMA-ES learns how to mutate, and NEAT evolves the shape of the network too. See
[CMA-ES and NEAT](../cmaes-neat.md).

### NoveltySearchPopulation, MapElitesPopulation

Reward different behaviours as well as high scores, and need a `--behaviour` section. See
[Novelty search and MAP-Elites](../diversity.md).

## Evolution (`--evolution`)

`GenerationalEvolution` (the default, alias `SingleSampleGenerationalEvolution`)
evaluates a generation, logs and saves it, then creates the next one. Key:
`supressmessages` turns off the per-generation output.

## Executors (`--executor`)

| Executor | Description |
|---|---|
| `ParallelTaskExecutor` | Spreads evaluations over processes. Default number of workers: all CPU cores. Alias `ConillonTaskExecutor`, so JBotEvolver cluster files run locally. |
| `SequentialTaskExecutor` | Everything in the current process. Useful for debugging and in notebooks. |

| Key | Default | Meaning |
|---|---|---|
| `workers` | all cores | Number of processes (ParallelTaskExecutor) |
| `maxbatch` | 4096 | Largest number of worlds simulated together in one process |
| `startmethod` | fork | How worker processes start: `fork` (fast, macOS and Linux) or `spawn` (used automatically where fork does not exist, such as Windows). The environment variable `PYBOTEVOLVER_START_METHOD` does the same. |

Without an `--executor` section, PyBotEvolver uses `ParallelTaskExecutor` on all cores.
`pybotevolver evolve --workers N` sets the number of processes.
