# Novelty search and MAP-Elites

Plain evolution keeps the genomes with the highest fitness. It gives you one solution, and it can
settle on the first idea that works. **Quality diversity** algorithms also reward genomes for
behaving differently, so one run gives several solutions to the same task:

* **Novelty search** chooses parents that behave unlike the others, or a mix of unusual and good.
* **MAP-Elites** keeps a table with the best genome of every kind of behaviour.

```bash
pybotevolver evolve examples/detour.conf            # MAP-Elites
pybotevolver map runs/detour                        # draw the table and list different solutions
pybotevolver view runs/detour --cell "4;9"          # watch the solution in one cell
```

The Colab notebook [`diversity_colab.ipynb`](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/diversity_colab.ipynb)
goes through all of this. In the [web app](web.md), choose the algorithm under *Which networks to copy*.

## Describing behaviour

Both need to know what makes two behaviours different. The `--behaviour` section turns each trial
into a few numbers from 0 to 1, averaged over the samples:

```text
--behaviour classname=SwarmBehaviour, features=speed;turning
```

| Feature | 0 to 1 |
|---|---|
| `speed` | Average speed, as a share of the robot's top speed |
| `turning` | How fast the robots turn, as a share of turning on the spot at full speed |
| `spread` | Average distance of the robots to the middle of the swarm (1 is half the arena) |
| `neighbour` | Average distance to the nearest robot (1 is half the arena) |
| `centre` | Average distance to the centre of the arena (1 is half the arena) |
| `alignment` | How much the robots point the same way |
| `touching` | Share of the time spent touching a wall or a robot |
| `carrying` | Share of the robots carrying a prey |
| `height` | Average height, as a share of the ceiling (3D) |
| `explored` | Share of the arena visited by the swarm, on a 10 × 10 grid |
| `finalx`, `finaly` | Average position of the robots at the end of the trial |

Without `features`, it uses `speed;spread`. If a task only uses part of a range, stretch it: `low=0;0.2` and
`high=0.5;1` give the values that count as 0 and 1, one per feature or one for all.

Some combinations are impossible, so a map is rarely full. A two-wheeled robot cannot drive at top
speed while it spins, for example.

You can add the section to any evolution. It changes nothing for `MuLambdaPopulation` and the
others, but their behaviours are saved, so that `pybotevolver map` can draw them for comparison.

### Your own description

Write a class in a [plugin](extending.md#plugins). It is called after every step, like a fitness function:

```python
import numpy as np
from pybotevolver.registry import register
from pybotevolver.evolution.behaviour import Behaviour

@register("behaviour")
class SidesBehaviour(Behaviour):
    """How much time the robots spend on the left and in the upper half of the arena."""
    names = ["left", "up"]

    def __init__(self, simulator, args):
        super().__init__(simulator, args)
        self.total = np.zeros((simulator.world.E, 2))

    def update(self, simulator):
        w = simulator.world
        self.total[:, 0] += (w.robot_pos[..., 0] < 0).mean(-1) / w.steps
        self.total[:, 1] += (w.robot_pos[..., 1] > 0).mean(-1) / w.steps

    def get_behaviour(self):
        return self.total          # (worlds, 2), from 0 to 1
```

## MAP-Elites

```text
--population classname=MapElitesPopulation, size=100, samples=2, generations=60, bins=10
```

Each behaviour value is cut into `bins` parts, which makes a grid of cells. Every generation,
genomes picked at random from the grid are mutated and tested. A child takes the cell of its
behaviour if the cell is empty or if it beats the genome there.

| Key | Default | Meaning |
|---|---|---|
| `size` | 100 | Children tested per generation |
| `bins` | 10 | Parts per behaviour value: one number, or one for each (`10;5`) |
| `resample` | 10 | Every so many generations, and in the last one, change the samples and test the whole map again instead of making children. 0 never does. |

All genomes in the map must have faced the same samples to be compared. That favours genomes that
happen to suit those samples, and `resample` weeds them out. When it does, cells can empty and
the best fitness can drop. The final map then shows scores you can trust more than those of the
generations before.

The log's Highest, Average and Lowest describe the map, not the children.

## Novelty search

```text
--population classname=NoveltySearchPopulation, size=100, samples=2, generations=60, noveltyweight=0.5
```

The novelty of a genome is the average distance between its behaviour and the most similar ones,
in the population and in an archive of past behaviours.

| Key | Default | Meaning |
|---|---|---|
| `noveltyweight` | 0.5 | 1 selects on novelty alone, the original novelty search. 0 selects on fitness alone. In between, both are scaled to 0–1 in each generation and mixed. |
| `neighbours` | 15 | How many of the most similar behaviours to compare with |
| `archiverate` | 0.05 | Chance that a genome's behaviour enters the archive |
| `archivesize` | 2000 | The oldest behaviours leave a full archive |
| `parents` | a fifth of `size` | Genomes that are copied and mutated |
| `elites` | 2 | Genomes copied unchanged. The fittest one is always copied too. |

Both take the [common keys](reference/evolution.md#common-keys) too, and can be resumed.

## Using the map

```text
$ pybotevolver map runs/detour --save map.png
```

It prints how many cells are filled and a few good solutions that behave differently, then draws
the map. `--cell` of `view` and `posteval` picks one of them. For runs of other algorithms the
map is put together from all the genomes they tested, and `--bins` sets its size. Those scores favour
lucky genomes, because nothing was tested again.

In Python:

```python
from pybotevolver import load_config, behaviour_map, post_evaluate

cfg = load_config("runs/detour/_showbest_current.conf")
m = behaviour_map(cfg)                  # also: population.map after evolve(cfg) with MAP-Elites
m.plot()
for cell in m.solutions(4):             # good cells (80% of the best or more) far from each other
    print(cell, m.fitness[cell], post_evaluate(cfg, m.genome(cell), samples=50).mean())
```

`m.coverage` is the share of filled cells, and `m.qd_score` the sum of their fitness, the usual
measure of quality and diversity together.

## What to expect

We compared the three algorithms with the same number of generations and genomes. To be fair, every genome in the
final maps was tested again before counting. Averages over the runs:

| | Plain evolution | Novelty search | MAP-Elites |
|---|---|---|---|
| **Drive to a light** (`speed;turning`, 8 runs each) | | | |
| Best fitness | 0.64 | 0.63 | 0.60 |
| Different behaviours with a fitness above 0.4 | 7.6 | 11.6 | 9.6 |
| Sum of fitness over the map | 7.2 | 10.5 | 9.2 |
| **Detour** (`finalx;finaly`, 16 runs each) | | | |
| Runs that found a way around the wall | 11 | 11 | 11 |
| Sum of fitness over the map | 15.2 | 22.8 | 18.0 |

So on these small tasks they find more kinds of good solutions, but not a better best one, and
they got stuck as often as plain evolution. In the literature the gain in the best solution
shows up on harder, more deceptive tasks.

Two tips:

* Choose features that say how a task is solved, not how well. If a feature is almost the
  fitness, the map has only bad cells at one end.
* The more random the behaviour, the more cells empty when the map is tested again. Use more
  `samples`, or features averaged over the trial instead of final positions.

## References

* J. Lehman and K. O. Stanley, *Abandoning objectives: evolution through the search for novelty
  alone*, Evolutionary Computation, 2011.
* J. Gomes, P. Urbano and A. L. Christensen, *Evolution of swarm robotics systems with novelty
  search*, Swarm Intelligence, 2013.
* J.-B. Mouret and J. Clune, *Illuminating search spaces by mapping elites*, arXiv:1504.04909, 2015.
