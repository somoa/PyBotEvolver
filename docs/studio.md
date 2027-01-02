# Notebooks: the Swarm Studio

The Swarm Studio is a notebook for programming swarms. You write Python in cells and see the
results under them: the robots driving, the learning curve while it trains, scores and charts.
There are examples for every part, and forms that write working code which you can then change.

```bash
pip install -e ".[web]"      # [web] installs PyTorch and Matplotlib. Without it: evolution only, no charts of your own
pybotevolver studio          # opens http://localhost:8001, and keeps the notebooks in the folder studio
pybotevolver studio my-work  # another folder
```

The [Swarm Lab](web.md) needs no programming. The Studio is for the next step: your own
scores, sensors and robot programs. They are separate apps, and both can run at the same time.
The page loads nothing from the internet.

## First steps

1. The first time, the Studio opens the notebook **First steps**. The robots are at the right.
2. Press the blue button at the top. It always does the next step: set up, watch, train and test.
3. Click a robot in the picture to see what it senses and does.
4. Press **Change** on the experiment, choose something else and run it again.

The bar at the top shows the four parts of an experiment and which are done. You can run any step at any time: the
steps that it needs run first. After a change, results that no longer fit say **Out of date**.

An experiment is shown as one line. **Show code** opens its text.

| Keys | |
|---|---|
| Shift+Enter | Run the step and go to the next |
| Ctrl+Enter or Cmd+Enter | Run the step |
| Alt+Enter | Run the step and add one below |
| Ctrl+S or Cmd+S | Save now. It also saves by itself |

**Stop** ends what is running. A training that you stop keeps what it has learned. If you close the page, the code goes
on, and the page shows what it missed when you open it again. It ends when you stop `pybotevolver studio`.

## Examples

**Examples**, at the top, has short examples that each show one thing. You can search in them, also for a name such as
`me.memory` or `world.wheel`.

| Subject | Examples |
|---|---|
| Program a robot | Do things in turn, remember something, use numbers instead of yes and no, keep away from walls, wander at random, keep a distance, different roles, let robots talk |
| Use the simulator | Change an experiment in code, take the steps yourself, run many worlds at once, plot what a robot senses, build walls, draw your own chart, break some robots |
| Train and test | Save what was learned, compare two ideas fairly, test with more robots, change the neural network |
| Extend it | Your own score, a score for the whole swarm, your own sensor, a sensor with directions, your own world, a new ability, a new kind of robot, your own neural network, your own way to evolve, parts in a file of your own |

**Open and try it** makes a new notebook with the example, ready to run. **Add to this notebook** puts it at the end of
the notebook that is open, and uses the experiment that is there if it has the right robots. Each example ends with ideas for what to
change. **Whole notebooks** are longer lessons.

## Steps that write code

**Add a step** between two cells opens a list of forms. Each writes ordinary code that you can edit. **Change** on such a step
opens the form again and writes the code anew. While you fill in an experiment, the robots at the right follow your choices.

| Step | What it writes |
|---|---|
| Experiment | A robot, a task and a way to train, as the text of an [experiment file](experiment-files.md) |
| Program the robots | Rules that drive the robots instead of a neural network |
| Watch | One trial that you can play, with robots that break down if you like |
| Train | Evolution or deep reinforcement learning |
| Test | Scores on layouts the robots have never seen |
| Your own score | A function that gives points to the robots |
| Your own sensor | A function that tells each robot something |
| Compare learning | Two learning curves in one chart |
| Chart | Matplotlib code for paths, scores or a measure during the trial |
| Try several values | A loop that trains once for each value of a setting |

The forms only offer what works with the experiment you choose. A robot without infrared sensors, for
example, gets a wall sensor for the program that drives around, and no choice of infrared.

## Help while you program

* **Under a robot program** the Studio tells how many situations your robot copes with, such as a light on its left. For the first
  one that goes wrong it asks a question. If that is not enough there is a hint, and then a pattern with gaps (`___`)
  to fill in. It tries the program with made-up sensor readings, so a robot that passes can still be bad at the task: watch and test it.
* The **Help** tab lists everything you can use in a cell, with the examples that use it. Its top shows
  the sensors and motors of your robots. It also names the building blocks of experiment files.
* **While you type**, the editor suggests names. `me.sense("` gives the sensors that your robots have, and
  choosing a function such as `watch` also adds its import. Point at a name to read what it does.
* **Under an error** there are suggestions when the Studio knows a likely fix. **Change and run** makes the change
  for you. Ctrl+Z or Cmd+Z in the cell takes it back.
* **Ideas for this notebook**, above the steps to add, fit what is in the notebook. Below them, **Variables of this notebook** lists what
  Python knows, and can start Python again.

## The functions

All are in `pybotevolver.studio`. They also work in Jupyter, where results are still pictures.

```python
from pybotevolver import load_config
from pybotevolver.studio import by_hand, curves, evaluate, train, watch, with_fitness, with_sensor

experiment = load_config("examples/phototaxis_rl.conf")   # or parse_conf_string("""...""")
```

| Function | What it does |
|---|---|
| `watch(what, seed=1, robots=None, stopped=0, blind=0)` | Simulates one trial and shows it |
| `train(experiment, name="", live=True)` | Trains it. Deep RL if the experiment has an `--rl` section, otherwise evolution |
| `evaluate(what, episodes=50, robots=None, stopped=0, blind=0)` | Scores it on new layouts, the same ones every time |
| `curves(a, b)` | Draws up to three learning curves in one chart |
| `with_fitness(experiment, function)` | A copy with your own score, which is also the reward in deep RL |
| `with_sensor(experiment, function, values=1)` | A copy whose robots have one more sensor |
| `by_hand(experiment, program)` | A copy whose robots follow your program |

`what` is an experiment or the result of `train`. The result has the `score`, the `history` of the
training, the `best_genome` (for evolution) and the `experiment`.

### Your own score or sensor

The function gets the simulated world after every step. Many trials run side by side, so
arrays have a row for each of the `world.num_envs` trials and a column for each of the `world.num_robots` robots.
Return an array of that shape.

```python
import numpy as np

def near_light(world):
    distance = np.linalg.norm(world.robot_pos - world.light_pos[:, :1], axis=-1)
    return 1 - distance / 6

result = train(with_fitness(experiment, near_light))
```

[Extending the simulator](extending.md) lists what is in the world.

### Your own robot program

The program is called for one robot at a time, at every step.

```python
def follow_light(me):
    light = me.sense("light")          # .front .left .back .right .strongest, from 0 to 1
    if light.left > light.right:
        me.wheels(0.2, 1)              # left and right wheel, from -1 to 1
    else:
        me.wheels(1, 0.2)

watch(by_hand(experiment, follow_light))
```

`me` also has `motors`, `say`, `fly`, `pick`, `memory`, `number`, `time` and `random()`. The
**Help** tab explains them. A program is called robot by robot, so it runs more slowly
than a trained swarm.

## Files

A notebook is an ordinary `.ipynb` file. You can open it in Jupyter, and you can put a notebook from Jupyter in
the folder. You can also download one as a Python script.

Some things of Jupyter are missing: magics such as `%timeit`, widgets, and `input()`. Lines that
start with `!` do run in the shell.

## Who can use it

**Whoever opens the Studio can run any program on your computer**, because that is what a notebook does.
So it listens only to your own computer, and only opens with the secret address that it prints.
That address changes each time you start it.

`--host 0.0.0.0` lets other computers in. Everyone with the address then has your access to your files,
and the connection is not encrypted. Do not use it for a class: let each student run the Studio on their
own computer, or use the [Swarm Lab](web.md#for-a-class), which runs no code of its users.

Open only notebooks that you trust. Opening one runs nothing, but running its cells does.

## Adding an example or a tool

A short example is one Python file in `pybotevolver/studio/examples/short/`, with its title, subject and the experiment that it starts from
in the first lines. `library.py` in the same package explains the format. The page needs no change, and the tests run every example.

Tools are in `TOOLS` in `pybotevolver/studio/tools.py`: a form (`fields`) and a function that returns the code.
The page needs no change. Everything that goes into the code must pass through `clean`, so that a name in a form
cannot become code. An option can say in `needs` what an experiment must have, see `abilities` in `lab.py`. `tests/test_studio.py` runs the code of every tool.
The questions and hints under a robot program are in `coach.py`.

The Help tab and the suggestions of the editor come from `pybotevolver/studio/api.py`, and those under errors from
`hints.py`. A test fails when something public is missing in the help, or an example in it does not run.

The editor is [CodeMirror](https://codemirror.net) (MIT licence), kept in one file. To build it again, with Node.js:

```bash
cd tools/codemirror
npm ci && npm run build
```
