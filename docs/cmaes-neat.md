# CMA-ES and NEAT

Plain evolution copies the best genomes and changes some genes at random. These two algorithms do more:

* **CMA-ES** learns how to change the weights: which ones together, and how much.
* **NEAT** also evolves the shape of the network. It starts without hidden neurons and adds neurons and connections.

```bash
pybotevolver evolve examples/cmaes.conf
pybotevolver evolve examples/neat.conf
pybotevolver network runs/neat              # draw the network that NEAT grew
```

The Colab notebook [`cmaes_neat_colab.ipynb`](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/cmaes_neat_colab.ipynb)
goes through both. In the [web app](web.md), choose them under *Algorithm*.

Both take the [common keys](reference/evolution.md#common-keys), except where noted, and can be resumed.

## CMA-ES

```text
--population classname=CMAESPopulation, size=20, episodes=5, generations=90
```

CMA-ES has no parents. It draws each generation from a cloud of possible genomes (a normal distribution),
then moves the centre of the cloud towards the best ones and stretches it in the directions that worked. It
works with any network.

**Use small populations and many generations.** It learns once per generation, so 20 genomes for 90
generations did much better than 60 for 30 in our tests, at the same cost.

| Key | Default | Meaning |
|---|---|---|
| `size` | 5 + 3·ln(genes) | Genomes per generation: 18 for 100 genes. More help when the fitness is very noisy. |
| `sigma` | 2 | Standard deviation of the genes in the first generation, as in the other algorithms |
| `mu` | half of `size` | How many of the best genomes move the centre |
| `separable` | off | Learn one step per gene instead of how genes go together. For genomes of a thousand genes or more, where the full version is slow. |

`mutation_rate` has no effect. The log shows the step size: how far from the centre the genomes are drawn.

The first genome of every generation is the centre itself. Late in a run it is often the best one.

## NEAT

```text
--controllers classname=NeuralNetworkController,
    network=(classname=GraphNetwork, hidden_nodes=10, inputs=auto, outputs=auto)
--population classname=NEATPopulation, size=60, episodes=5, generations=30
```

NEAT needs a [`GraphNetwork`](reference/controllers.md#networks), which can have any shape. `hidden_nodes` is the most
hidden neurons it may grow. In the first generation, every input is connected to every output and there are no
hidden neurons. Then children can get a new connection, or a new neuron in the middle of a connection.

* A connection can go backwards, or from a neuron to itself. It then carries the value of the step before,
  which gives the robot a memory.
* Every new connection gets a number, the same in all genomes. Those numbers show which connections of two
  networks match, so that networks of different shapes can be crossed.
* Similar networks form a **species**, and species share out the next generation by their average fitness. A new
  shape competes with its own kind first, and has time to tune its weights.

| Key | Default | Meaning |
|---|---|---|
| `add_neuron` | 0.1 | Chance that a child gets a new neuron |
| `add_connection` | 0.2 | Chance that a child gets a new connection |
| `enable_connection` | 0.02 | Chance that a connection that was switched off comes back |
| `recurrent` | on | `0` allows no backward connections, so no memory |
| `mutation_rate` | 0.1 | Chance that each weight changes |
| `mutation_sigma` | 1 | Standard deviation of those changes |
| `crossover_rate` | 0.75 | Chance that a child has two parents. It takes the shape of the better one. |
| `species` | 8 | How many species to aim for. The similarity they need adjusts by itself. |
| `survival` | 0.2 | Share of each species that can have children |
| `stagnation` | 15 | Generations without a better fitness after which a species dies out. The one with the best genome never does. |
| `weight_difference` | 0.4 | How much different weights count when comparing networks. Each connection that only one has counts 1. |

The best genome, and the best of every species of more than five, are copied unchanged.

With a [PolicyController](reference/controllers.md#policycontroller-different-controllers-for-different-robots), each
group grows its own network. Every group that evolves must use a `GraphNetwork`. Evolvable sensor parameters evolve as usual.

### Seeing the network

```text
$ pybotevolver network runs/neat --save network.png
```

It lists the connections and draws them: inputs on the left, outputs on the right, blue for positive weights and
orange for negative ones, thicker for stronger. Dashed connections carry the value of the step before, and a ring joins a neuron to itself. `--generation`
shows an earlier network. In Python:

```python
from pybotevolver import load_config, evolved_networks

graph, = evolved_networks(load_config("runs/neat/_showbest_current.conf"))   # one per group that evolves
graph.plot()
print(graph.hidden, graph.links)          # links: (from, to, weight, carries the step before)
```

## What to expect

We trained three tasks of the [web app](web.md), with its simple robot, on 1800 networks each, 4 trials per network. Then we
scored the best network of the last generation on 50 new layouts. Averages of 8 runs, ± the standard error:

| Population × generations, network | Find the light | Gather together | Collect food |
|---|---|---|---|
| Plain, 60 × 30, CTRNN | 0.67 ± 0.01 | 0.78 ± 0.01 | 14.9 ± 0.8 |
| Plain, 20 × 90, CTRNN | 0.70 ± 0.01 | 0.80 ± 0.01 | 17.4 ± 1.7 |
| Plain, 60 × 30, no hidden neurons | 0.72 ± 0.01 | 0.82 ± 0.00 | 18.0 ± 0.9 |
| CMA-ES, 20 × 90, CTRNN | 0.70 ± 0.01 | 0.80 ± 0.00 | 21.0 ± 1.0 |
| NEAT, 60 × 30 | 0.70 ± 0.01 | 0.82 ± 0.00 | 17.3 ± 1.0 |

* **CMA-ES** had the best average on the hardest task, collecting food. Against plain evolution with the same small
  population, 8 runs are too few to be sure of that lead. On the two easy tasks they were equal.
* **NEAT** beat plain evolution of a CTRNN with the same population, but not plain evolution of a network without
  hidden neurons. So here the gain came from starting simple, not from the shapes it found: these tasks do not need
  hidden neurons. Expect more from NEAT when a task does, and you do not know how many.

## References

* N. Hansen, *The CMA evolution strategy: a tutorial*, arXiv:1604.00772, 2016.
* R. Ros and N. Hansen, *A simple modification in CMA-ES achieving linear time and space complexity*, PPSN, 2008.
* K. O. Stanley and R. Miikkulainen, *Evolving neural networks through augmenting topologies*,
  Evolutionary Computation, 2002.
