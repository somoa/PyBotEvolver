# Notebooks: the Swarm Studio

The Swarm Studio is a notebook for programming swarms. You write Python in cells and see the
results under them: the robots driving, the learning curve while it trains, scores and charts.
If you do not know how to start, its **tools** write working code for you, which you can then change.

```bash
pip install -e ".[web]"      # [web] installs PyTorch and Matplotlib. Without it: evolution only, no charts of your own
pybotevolver studio          # opens http://localhost:8001, and keeps the notebooks in the folder studio
pybotevolver studio my-work  # another folder
```

The [Swarm Lab](web.md) needs no programming. The Studio is for the next step: your own
scores, sensors and robot programs. They are separate apps, and both can run at the same time.
The page loads nothing from the internet.

## First steps

1. Open **First steps** from the examples in the **Notebooks** tab. You get your own copy.
2. Press **Run all**, or click a cell and press Shift+Enter.
3. Click a robot in the picture to see what it senses and does.
4. Change something in a cell and run it again.

| Keys | |
|---|---|
| Shift+Enter | Run the cell and go to the next |
| Ctrl+Enter or Cmd+Enter | Run the cell |
| Alt+Enter | Run the cell and add one below |
| Ctrl+S or Cmd+S | Save now. It also saves by itself |

**Stop** ends what is running. A training that you stop keeps what it has learned. **Restart**
starts Python again with no variables. If you close the page, the code goes on, and the page
shows what it missed when you open it again. It ends when you stop `pybotevolver studio`.

## Tools that write code

Each tool is a form that adds a cell. Its code is ordinary code that you can edit. **Change
settings** on such a cell opens the form again and writes the cell anew.

| Tool | What it writes |
|---|---|
| Experiment | A robot, a task and a way to train, as the text of an [experiment file](experiment-files.md) |
| Your own score | A function that gives points to the robots |
| Your own sensor | A function that tells each robot something |
| Program a robot | Rules that drive the robots instead of a neural network |
| Watch a trial | One trial that you can play, with robots that break down if you like |
| Train | Evolution or deep reinforcement learning |
| Test | Scores on layouts the robots have never seen |
| Compare learning | Two learning curves in one chart |
| Chart | Matplotlib code for paths, scores or a measure during the trial |
| Try several values | A loop that trains once for each value of a setting |

The forms only offer what works with the experiment you choose. A robot without infrared sensors, for
example, gets a wall sensor for the program that drives around, and no choice of infrared.

## Help and suggestions

* The **Help** tab lists everything you can use in a cell, with examples to add with one click. Its top shows
  the sensors and motors of your robots. It also names the building blocks of experiment files.
* **While you type**, the editor suggests names. `me.sense("` gives the sensors that your robots have, and
  choosing a function such as `watch` also adds its import. Point at a name to read what it does.
* **Under an error** there are suggestions when the Studio knows a likely fix. **Change and run** makes the change
  for you. Ctrl+Z or Cmd+Z in the cell takes it back.
* **What to do next**, above the tools, has ideas that fit what is in the notebook.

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
| `evaluate(what, layouts=50, robots=None, stopped=0, blind=0)` | Scores it on new layouts, the same ones every time |
| `curves(a, b)` | Draws up to three learning curves in one chart |
| `with_fitness(experiment, function)` | A copy with your own score, which is also the reward in deep RL |
| `with_sensor(experiment, function, values=1)` | A copy whose robots have one more sensor |
| `by_hand(experiment, program)` | A copy whose robots follow your program |

`what` is an experiment or the result of `train`. The result has the `score`, the `history` of the
training, the `genome` (for evolution) and the `experiment`.

### Your own score or sensor

The function gets the simulated world after every step. Many trials run side by side, so
arrays have a row for each of the `world.E` trials and a column for each of the `world.N` robots.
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

## Adding a tool

Tools are in `TOOLS` in `pybotevolver/studio/tools.py`: a form (`fields`) and a function that returns the code.
The page needs no change. Everything that goes into the code must pass through `clean`, so that a name in a form
cannot become code. An option can say in `needs` what an experiment must have, see `abilities` in `lab.py`. `tests/test_studio.py` runs the code of every tool.

The Help tab and the suggestions of the editor come from `pybotevolver/studio/api.py`, and those under errors from
`hints.py`. A test fails when something public is missing in the help, or an example in it does not run.

The editor is [CodeMirror](https://codemirror.net) (MIT licence), kept in one file. To build it again, with Node.js:

```bash
cd tools/codemirror
npm ci && npm run build
```
