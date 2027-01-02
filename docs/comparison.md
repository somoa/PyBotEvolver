# Comparing methods

Is deep reinforcement learning better than evolution for your task? Is CMA-ES better than plain evolution? One run
of each does not tell: with another random seed the order can turn around. `pybotevolver compare` trains each
method many times, tests every result on the same new layouts, and writes a report with charts, tables and
statistics, ready for a paper or a class report.

```bash
pybotevolver compare "Evolution=examples/phototaxis.conf" "Deep RL=examples/phototaxis_rl.conf" \
    --runs 10 --experience 400000 --output runs/light_comparison
```

This takes about a minute and a half on four cores. Then open `runs/light_comparison/report.html`.

The Colab notebook [`comparison_colab.ipynb`](https://colab.research.google.com/github/somoa/PyBotEvolver/blob/main/notebooks/comparison_colab.ipynb)
goes through a comparison step by step. In the [web app](web.md), put two or three runs of a task on the chart and
press **Repeat and compare**.

## Choosing the methods

Each method is `"NAME=FILE"`: an experiment file and the name it gets in the charts. Settings after the file change
it for that method only:

```bash
pybotevolver compare \
    "Plain=examples/phototaxis.conf" \
    "CMA-ES=examples/phototaxis.conf --population classname=CMAESPopulation, size=20, episodes=5" \
    --experience same --output runs/algorithms
```

An experiment with an `--rl` section is trained with [deep RL](rl.md), any other with evolution. You can compare up
to eight methods, and they can be anything that fits in an experiment file: algorithms, networks, sensors,
population sizes, or training with and without [`--variation`](real-robots.md).

| Option | Default | Meaning |
|---|---|---|
| `--output DIR` | | Folder for the results |
| `--runs N` | 10 | Runs of each method |
| `--experience N` | as in the files | Robot-steps of training for every run (one robot-step is one robot acting for one simulation step). `same` gives every method as many as the longest one. |
| `--samples N` | 100 | Layouts that each controller is tested on |
| `--points N` | 10 | Tests during each training, for the learning curves |
| `--seed S` | 1 | Seed of the first run. Run 2 uses S + 1, and so on. |
| `--jobs N` | all cores | Runs at the same time. Each one uses one core. Lower it if deep RL runs out of memory. |
| `--title`, `--score-name` | | What the report calls the comparison and the score |
| `--set "ARGS"` | | Settings for all the methods |

**Stopping and continuing.** Finished runs are kept. The same command does only the ones that are missing, so
you can stop with Ctrl+C, raise `--runs` later or add a method. `pybotevolver compare DIR` writes the report again
without training.

## What makes it fair

* **The same test for everybody.** The final controller of each run is tested on layouts that no training used, the same
  ones for all. The fitness seen during training would not do: evolution reports its luckiest genome, and deep RL
  a controller that is still exploring.
* **The same world.** All are tested in the environment and with the fitness function of the *first* method, even if
  they trained with others. The report says when they did.
* **The same experience**, if you ask for it with `--experience`. Evolution rounds it to whole generations and PPO
  to whole rollouts.
* **Same experience is not same time.** A robot-step of deep RL takes far more computing than one of evolution. If
  simulation is what costs you, compare by experience. If waiting is, give the faster method more. The
  report shows both.
* **Tuning counts.** The report compares the settings in your files, not evolution and deep RL in general.
  Spend the same effort on tuning each one.

## Reading the report

Each run counts as **one** result: the average of its controller over the test layouts. Using the 100 layouts of one run as
100 results would make almost any difference look real.

* **Mean and 95% interval**: where the true average of the method probably is (Student's t over the runs).
* **A beats B**: the chance that a run of A scores higher than a run of B (Vargha and Delaney's A). 50% means equally good.
* **p**: how often two equally good methods would differ at least this much by chance. It comes from a
  two-sided exact Mann-Whitney U test, which does not assume that scores follow a normal distribution. With three or more methods it is
  corrected for the number of pairs (Holm).

A *p* above 0.05 does not show that two methods are equal, only that these runs cannot tell them apart. With very
few runs it can never go below 0.05: two methods need at least 4 runs each, and three need 5. Ten is a good
start. Decide the number before you look: adding runs until *p* drops below 0.05 finds differences that are not there.

| File | Content |
|---|---|
| `report.html` | Everything in one page, with a *Method* paragraph you can adapt |
| `final_scores`, `learning_curves` | The charts, as `.png` and as `.pdf` for papers |
| `summary.tex` | The two tables for LaTeX |
| `summary.csv`, `pairs.csv` | The same tables for a spreadsheet |
| `runs.csv`, `curves.csv`, `layouts.csv` | The score of every run, during training, and on every layout, for your own analysis |
| `runs/<method>/<seed>/` | Every training run, a normal output folder: `pybotevolver view runs/light_comparison/runs/deep-rl/3` |

The charts need Matplotlib (`pip install -e ".[viewer]"`).

## An example: the answer depends on the experience

We compared three methods on driving to a light (`examples/phototaxis.conf` and `phototaxis_rl.conf`; CMA-ES with
`size=20, episodes=5`), 10 runs of each, at two amounts of experience. Mean score with its 95% interval, and training time per run on
one core:

| | 400,000 robot-steps | 4 million robot-steps |
|---|---|---|
| Evolution | 0.434 (0.364 to 0.503), 0.3 s | 0.626 (0.604 to 0.647), 2.5 s |
| CMA-ES | 0.403 (0.288 to 0.517), 0.4 s | 0.641 (0.634 to 0.648), 3.8 s |
| Deep RL (PPO) | 0.614 (0.611 to 0.617), 18 s | 0.622 (0.617 to 0.627), 2.8 min |

* With little experience, deep RL won clearly: every one of its runs beat every run of evolution (p < 0.001).
* With ten times more, evolution caught up and CMA-ES was slightly ahead of both (p = 0.029 against evolution, 0.002 against
  deep RL). The gaps are now small: 0.02 between first and last.
* Evolution needed ten times the experience to reach what deep RL reached, but a seventh of the time.

This is one easy task with the settings of the examples. Yours may give another order, which is the point of the command.

## From Python

```python
from pybotevolver import compare, load_comparison, load_config

res = compare({"Evolution": load_config("examples/phototaxis.conf"),
               "Deep RL": "examples/phototaxis_rl.conf"},
              output="runs/light_comparison", runs=10, experience=400_000)

for line in res.findings():
    print(line)
res.plot_scores()                       # Matplotlib axes, to change as you like
res.plot_curves()
res["Deep RL"].scores                   # the score of every run
res.pairs()[0]["p"]
res = load_comparison("runs/light_comparison")       # later, without training
```

Every run is a separate process, so components of your own must be in a [plugin file](extending.md), not in
the notebook or script itself.

## References

* H. B. Mann and D. R. Whitney, *On a test of whether one of two random variables is stochastically larger than the
  other*, Annals of Mathematical Statistics, 1947.
* S. Holm, *A simple sequentially rejective multiple test procedure*, Scandinavian Journal of Statistics, 1979.
* A. Vargha and H. D. Delaney, *A critique and improvement of the CL common language effect size statistics of McGraw
  and Wong*, Journal of Educational and Behavioral Statistics, 2000.
