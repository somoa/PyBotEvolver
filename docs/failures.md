# Robot failures

Swarms are said to be robust: when a robot breaks down, the others carry on. Whether that is true
depends on the task and on the controller. This page is about measuring it, by letting robots stop, or
lose their sensors, in the middle of a trial.

```bash
pybotevolver evolve examples/collective_transport.conf
pybotevolver failures runs/collective_transport
```

The [notebook](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/failures_colab.ipynb)
goes through it step by step, and the [web app](web.md) has it below the arena.

## The `failures` command

It takes the best controller and repeats the same 100 trials with no failures, then with one robot
failing halfway, two, and so on up to all of them. It prints a table and draws it:

```text
Average fitness over the same 100 trials, and how much of the undamaged swarm's is left:
robots that fail          they stop  they lose sensors
               0      0.4510 (100%)      0.4510 (100%)
               1      0.4271 ( 95%)      0.4384 ( 97%)
               2      0.3905 ( 87%)      0.4175 ( 93%)
               3      0.3406 ( 76%)      0.4029 ( 89%)
               4      0.2550 ( 57%)      0.3618 ( 80%)
               5      0.2476 ( 55%)      0.3447 ( 76%)
               6      0.2398 ( 53%)      0.3294 ( 73%)
```

| Option | Default | Meaning |
|---|---|---|
| `--robots "0;1;3"` | none up to all | Which numbers of failing robots to try |
| `--samples N` | 100 | Trials for each number |
| `--save FILE.png` | | Save the picture instead of opening a window |
| `--no-plot` | | Only print |
| `--generation N`, `--cell "C;R"`, `--seed S`, `--workers N` | | As for [`posteval`](running.md#posteval) |

To change when and how they fail, set the section described below. The numbers of failing robots
come from the command:

```bash
pybotevolver failures runs/forage --set "--failures start=0"           # from the first step
pybotevolver failures runs/forage --set "--failures sensorids=3"       # only the sensor with id 3 can fail
```

It works for controllers trained with [reinforcement learning](rl.md) too.

## The `--failures` section

```text
--failures robots=2, sensors=1, start=0.25, end=0.75
```

In every trial two robots stop and another one loses its sensors, each at a random moment between a
quarter and three quarters of the trial.

| Key | Default | Meaning |
|---|---|---|
| `robots` | 0 | How many robots stop: a number, or a share of the swarm such as `40%` |
| `sensors` | 0 | How many robots lose their sensors: a number or a share. They are other robots than those that stop, as long as there are enough. |
| `sensorids` | all | Which sensors fail, by `id`, separated by `;` |
| `among` | all | Which robots can fail: `0-2`, `even`, `0;4`... Useful with [groups](reference/controllers.md#policycontroller-different-controllers-for-different-robots), or to break only the predators of a hunt. |
| `start` | 0.5 | Earliest moment of a failure, as a share of the trial |
| `end` | `start` | Latest moment. Each robot gets its own random moment between the two. |

It works with every command that takes an experiment, for example to watch it:

```bash
pybotevolver view runs/collective_transport --set "--failures robots=2,sensors=1"
```

In the replay, a cross marks a robot that has stopped, and an orange ring one without sensors.

### What a broken robot does

* It stops for the rest of the trial. Its body stays, so others can bump into it, sense it and push it aside.
* It drops what it carries, picks nothing up, sends no messages, and its controllable lights go off.
* It does not count among the robots that push a heavy object, and a broken predator catches nothing.
* A flying robot sinks to the floor.
* It still counts in the fitness. In tasks that average over the robots, such as flocking, the score
  falls because of the stopped robots themselves, even if the others do as well as before.

A robot without sensors keeps running its controller, but all the failed sensors read 0, as if there was
nothing around.

Which robots fail, and when, depends only on the seed of the trial. All genomes of a generation face the same
failures, and with more failures the same robots fail plus some others.

Small lasting flaws, such as a sensor that reads too high, are the job of
[`--variation`](real-robots.md#train-for-the-real-world). Both sections can be used together.

## Reading the result

Compare with the work that is lost. If one of five robots stops halfway, the swarm loses a tenth of its
robot time. Robots that work side by side without helping each other should then keep about 90% of the
score. Less means that the others needed it, or that it is in their way. More means that they made up for it.

This is what the examples keep when two robots fail halfway (200 trials for each controller):

| Example | Robots | Share of the robots' time lost | Kept when two stop | Kept when two lose their sensors |
|---|---|---|---|---|
| `collective_transport.conf` | 6 | 17% | 92% | 95% |
| `forage.conf` | 5 | 20% | 79% | 84% |
| `flocking.conf` | 8 | 12% | 76% | 76% |
| `dispersion.conf` | 10 | 10% | 100% | 100% |

* **Transport** has spare robots: three are enough to move the object. With four of the six stopped, the
  score drops to 65%.
* **Foraging** loses what the stopped robots would have brought. The others do not make up for it.
* **Flocking** loses more than its share, because a robot scores by travelling with *all* the others. One of three
  evolved flocks kept 90% even with its robots blind: once they go the same way, they just drive on.
* **Dispersion** is over by halfway: the robots have spread out and stay there. When two of them fail from
  the first step (`start=0`), the swarm keeps 85%.

The transport and flocking numbers average three evolutions, the others are one evolution each.

## Training with failures

Put the section in the experiment to evolve or train with failures:

```bash
pybotevolver evolve examples/collective_transport.conf --set "--failures robots=2,start=0,end=1"
```

Do not expect too much. We evolved the transport example three times with and three times without
failures and tested all six on the same 200 trials:

| Robots that stop halfway | Evolved without failures | Evolved with failures |
|---|---|---|
| 0 | 0.466 | 0.440 |
| 1 | 0.452 | 0.436 |
| 2 | 0.428 | 0.426 |
| 3 | 0.387 | 0.403 |
| 4 | 0.302 | 0.313 |

The swarms evolved with failures lose less when robots stop, but they start from a lower score, and the
runs differ from each other (0.38 to 0.54 with all robots working) more than the two groups do. In a fourth pair, the swarm evolved with failures was worse with any number of
stopped robots. In the
flocking example it made no difference to stopped robots at all. So evolve several times, with other
`--random-seed` values, before you conclude that it helps in your task.

## From Python

```python
from pybotevolver import load_config, best_genome, failure_test, plot_failures, with_failures

cfg = load_config("runs/collective_transport/_showbest_current.conf")
results = failure_test(cfg, best_genome(cfg), samples=100)   # {"robots": {0: scores, 1: scores...}, "sensors": {...}}
plot_failures(results)

two_fail = with_failures(cfg, robots=2, start=0.25)          # a copy of the experiment, for make_simulator
```

In a simulation, `sim.failures.broken` and `sim.failures.blind` (worlds, robots) say who has failed so far.
