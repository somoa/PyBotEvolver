# Running experiments

Everything is done with the `pybotevolver` command. Each subcommand takes an experiment
file (`.conf`, `.yaml`, `.json`) or an output folder, plus any number of
`--set "ARGS"` options that add lines to the experiment (see
[Experiment files](experiment-files.md#overriding-and-merging-sections)).

```bash
pybotevolver evolve   EXPERIMENT [--output DIR] [--workers N] [--quiet]
pybotevolver view     EXPERIMENT|FOLDER [--generation N] [--seed S] [--steps N]
                      [--speed K] [--interval MS] [--save FILE.gif|FILE.mp4] [--cell "C;R"]
pybotevolver posteval EXPERIMENT|FOLDER [--samples N] [--seed S] [--generation N] [--workers N] [--cell "C;R"]
pybotevolver failures EXPERIMENT|FOLDER [--robots "0;1;3"] [--samples N] [--save FILE.png] [--no-plot]
pybotevolver map      FOLDER [--save FILE.png] [--solutions N] [--bins "A;B"] [--generation N] [--no-plot]
pybotevolver network  FOLDER [--save FILE.png] [--generation N] [--cell "C;R"] [--no-plot]
pybotevolver info     EXPERIMENT
pybotevolver bench    EXPERIMENT [--worlds N]
pybotevolver convert  EXPERIMENT OUTPUT.yaml|OUTPUT.json|OUTPUT.conf
pybotevolver train-rl EXPERIMENT [--output DIR] [--timesteps N] [--worlds N]
                      [--trainer auto|sb3|multigroup|alternating] [--seed S] [--quiet]
pybotevolver compare  "NAME=EXPERIMENT" "NAME=EXPERIMENT" ... --output DIR [--runs N] [--experience N|same]
```

`train-rl` trains controllers with deep reinforcement learning instead of evolution; see
[Deep reinforcement learning](rl.md). `view`, `posteval` and `info` also work on its output
folders.

`pybotevolver EXPERIMENT` with no subcommand means `evolve`. `python -m pybotevolver`
works the same way.

## evolve

Runs the evolution and prints one line per generation:

```text
Generation 12   Highest: 6.2000  Average: 2.1340  Lowest: 0.0000  (0.91s)
```

Highest, Average and Lowest are the best, mean and worst fitness in the population.
Each one is the average over that generation's samples.

| Option | Meaning |
|---|---|
| `--output DIR` | Save results here (overrides `--output` in the file). Without any output, nothing is saved. |
| `--workers N` | Number of processes. Default: all CPU cores (or what `--executor` says). |
| `--quiet` | Do not print generations |

You can stop a run with Ctrl+C. Every finished generation is already saved.

## The output folder

```text
runs/forage/
├── _arguments.conf          the experiment exactly as it was run
├── _fitness.log             best, average and worst fitness of every generation
├── _generationnumber        number of the last saved generation
├── _restartevolution.conf   evolve this file to resume the run
├── _showbest_current.conf   view or post-evaluate this file to see the best controller
├── populations/
│   └── populationN.npz      every genome and fitness of generation N
└── show_best/
    └── showbestN.conf       best controller of generation N
```

`_fitness.log` is tab separated and can be plotted with any spreadsheet or with:

```python
import numpy as np, matplotlib.pyplot as plt
g, best, avg, worst = np.loadtxt("runs/forage/_fitness.log", comments="#", unpack=True)
plt.plot(g, best, label="best"); plt.plot(g, avg, label="average"); plt.legend(); plt.show()
```

## Resuming and extending a run

```bash
pybotevolver evolve runs/forage/_restartevolution.conf
pybotevolver evolve runs/forage/_restartevolution.conf --set "--population +generations=300"
```

The run continues from the last saved generation with the same random sequence, as if
it had never stopped. Raise `generations` to go further than first planned.

## view

Replays the best controller in an animated window. It works for 2D and 3D worlds.

| Option | Default | Meaning |
|---|---|---|
| `--generation N` | last | Replay the best of generation N |
| `--cell "C;R"` | the best | Replay a cell of the [behaviour map](diversity.md) instead, such as `"3;7"` |
| `--seed S` | the experiment's seed | Starting configuration to replay. Try several. |
| `--steps N` | from the file | Length of the replay |
| `--speed K` | 1 | Simulation steps per drawn frame |
| `--interval MS` | 30 | Milliseconds between frames |
| `--save FILE` | | Write `.gif` (needs Pillow) or `.mp4` (needs ffmpeg) instead of opening a window |

What you see in 2D: the nest is the grey disc, prey are small blue dots, robots are
circles with a line showing their heading, and a robot carrying a prey is red. The dashed
circle is the forage limit. Walls are blue rectangles and light poles orange.
For 3D, see [3D worlds](3d.md#viewing-3d-runs).

Viewing an experiment file that has never been evolved runs a random controller. This is
handy for checking a new environment.

## posteval

Evaluates one controller on many fresh random samples and prints the mean, standard
deviation, minimum and maximum fitness. Use it to compare runs fairly: the fitness
printed during evolution comes from only a few samples and favours lucky genomes.

```bash
pybotevolver posteval runs/forage --samples 200
pybotevolver posteval runs/forage --generation 50 --samples 200
```

## failures

Repeats the post-evaluation with more and more robots that stop, or lose their sensors, halfway. See
[Robot failures](failures.md).

## map

For runs with a `--behaviour` section: draws the best controller found for each kind of behaviour, and
lists a few good ones that differ. See [Novelty search and MAP-Elites](diversity.md#using-the-map).

## network

For runs evolved with [NEAT](cmaes-neat.md#neat): lists the connections of the best network and draws it.

## info

Prints the robots, sensors (with the number of values each gives the network),
actuators, network size and genome length, without running anything. Use it to check an
experiment file.

## bench

Measures simulation speed on one core with random controllers:

```text
200 worlds x 1000 steps in 2.19s on one core (10.97 ms per world, 91,200 world-steps/s)
```

## convert

Writes the experiment in another format. The output file's extension picks it:

```bash
pybotevolver convert examples/forage.conf forage.yaml
pybotevolver convert runs/forage forage_used.conf   # the experiment as it was run
```

## export

Turns a trained controller into a program for a real Thymio II or e-puck2. See
[Real robots](real-robots.md#the-export-command).

```bash
pybotevolver export runs/thymio_explore
```

## compare

Trains several methods many times each and writes a report on which is better, with charts and statistics. See
[Comparing methods](comparison.md).

## Reproducibility

A run is fully determined by the experiment file, `--random-seed` and the number of
workers. Running it again with the same number of workers gives the same fitness values.
With a different number of workers, the in-run noise (wheel noise, failed picks) is
drawn differently, so the numbers change slightly while the starting configurations stay
the same. All genomes of a
generation are tested on the same samples, so they compete on equal terms.

## How long will it take?

Time per generation is roughly *population size × samples × steps × robots*. On an
8-core laptop the foraging example (100 genomes × 5 samples × 1000 steps, 5 robots)
takes about 0.9 s per generation. Things that slow it down:

* many robots or many prey (sensors compare every pair),
* `WallRaySensor` (it traces rays against every wall),
* 3D worlds (about twice the cost of 2D),
* `java_math=1` (about half the speed).

To get results faster, start with a smaller population or fewer samples, or
use `increase_steps_per_run`/`increase_episodes_per_individual` (see
[Evolution](reference/evolution.md)).
