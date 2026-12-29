# Web app: the Swarm Lab

The Swarm Lab is a web page for playing with evolution and deep reinforcement learning of
swarm controllers. You choose a task, change its settings, press **Train** and watch the
robots improve. It needs no programming. To write your own code, use the [Swarm Studio](studio.md).

```bash
pip install -e ".[web]"      # leave out [web] for evolution only: it installs PyTorch
pybotevolver web             # opens http://localhost:8000
```

The very first start compiles the simulator, which takes up to a minute. The page loads nothing
from the internet, so it also works in a classroom without a connection.

## What you can do

First choose a robot. Each one has the size, speed and sensors of the real robot, an arena that suits
it, and the tasks it can do. [Robots](reference/robots.md) says how they are modelled.

| Robot | What is special about it | Tasks |
|---|---|---|
| Simple robot | An idealised two-wheeled robot. You choose its speed. | All four on the ground |
| Thymio 2 | Turns about wheels behind its centre. Seven infrared sensors. | All four on the ground |
| e-puck2 | Small. Eight infrared sensors all around. | All four on the ground |
| Kilobot | 3 cm wide, 1 cm/s, senses no directions. Robots can talk to neighbours within 10 cm. | Find the light, spread out |
| Crazyflie | A quadcopter that needs time to speed up and brake. In 2D it is shown from above and from the side. | Its own two, in the air |

The Thymio 2 and the e-puck2 also get sensors that the real robots do not have, such as one that
tells the direction of the nest: the tasks need them.

| Task | The robots learn to | Score |
|---|---|---|
| Find the light | Drive to a lamp, or away from it | How much of the way each robot has covered |
| Gather together | Meet, sensing only each other | How close the robots are to each other |
| Spread out | Watch as much floor as possible | Floor watched, out of the most possible |
| Collect food | Bring food items to a nest | Items delivered in one trial |
| Cross the obstacles | Fly between floating balls to a target | How much of the way each robot has covered, plus 1 while in the target |
| Collect floating food | Bring food floating in the air to a nest | Items delivered in one trial |

* **Change the task**: number of robots, what they sense and how far, arena size, trial length.
  The arena shows the result straight away, with untrained robots.
* **Choose how to train**: evolution (population, generations, mutation, type of network, and the
  algorithm, such as [CMA-ES, NEAT](cmaes-neat.md), [novelty search or MAP-Elites](diversity.md)) or deep RL with PPO (experience, learning rate, how far ahead it looks, exploration).
  **Controllers** set to two gives each half of the swarm its own controller.
* **Watch the training**: the learning curve grows while the arena plays the newest controller.
  Drag the generation slider, or click the curve, to see how the robots behaved earlier.
* **See different solutions**: the behaviour map of an evolution shows the best network for each way of
  behaving, such as slow or fast. Click a square to watch and test that one.
* **See the network grow**: runs of [NEAT](cmaes-neat.md) show a drawing of the evolved network, for every generation.
* **See it in 3D**: switch between **2D** and **3D** below the arena. Drag to turn the view, scroll or pinch to zoom
  and right-drag to move. With the keyboard, use the arrows, plus and minus. Choose a robot and tick **Follow robot** to
  travel with it. The robots look like the real ones, in simplified form. In a big arena both views draw robots
  and food a little larger than they are, so that you can see them. It needs a browser with WebGL, which nearly all have.
* **Look inside a robot**: click one to see what it senses and does as it moves.
* **Test**: score a controller on 50 layouts it has never seen, with as many robots as you like.
  Every run is tested on the same 50, so the results can be compared.
* **Let robots fail**: below the arena, choose how many robots stop, or lose their sensors, halfway
  through the trial. It applies to what you watch and to the test, not to the training. See [Robot failures](failures.md).
* **Compare** up to three runs of a task, by experience or by training time.
* **Share or keep**: *Copy link* lets anybody who can reach the server watch a run.
  *Download experiment* saves it as an [experiment file](experiment-files.md) for
  `pybotevolver evolve` or `pybotevolver train-rl`.

The learning curves of the two methods do not measure the same thing: evolution shows the best
network of each generation, deep RL the average of a controller that is still exploring. Use
**Test** to compare them.

One run of each can still be luck. With two or three runs on the chart, **Repeat and compare** trains each setup 5, 10
or 20 more times and gives you a report with charts and statistics, and the files for a paper. See
[Comparing methods](comparison.md). It counts as one run in the queue, and `--max-minutes` applies to the whole comparison: when
the time is up, the report covers the runs that have finished.

## For a class

One computer can serve a whole class:

```bash
pybotevolver web --host 0.0.0.0 --max-runs 4 --max-minutes 10
```

Students open `http://<address of that computer>:8000`. Each browser sees its own runs. Runs that
do not fit wait in a queue, and a student can have five waiting or training.

| Option | Default | Meaning |
|---|---|---|
| `--host` | 127.0.0.1 | `0.0.0.0` lets other computers in |
| `--port` | 8000 | |
| `--max-runs` | 2 | Runs that train at the same time |
| `--workers` | cores / max-runs | Processes used by each evolution |
| `--max-minutes` | 30 | Longest training time per run, 0 for no limit. A run that reaches it keeps what it learned. |
| `--data` | runs/web | Folder with one folder per run. Delete old ones to free space. |
| `--no-browser` | | Do not open the browser |

There are no accounts or passwords. On a public address, put the server behind a web server that
adds HTTPS and, if you need it, a login. Visitors can only choose from the settings on the page;
they cannot send code or experiment files.

### With Docker

```bash
docker build -t swarm-lab .
docker run -p 8000:8000 -v swarm-runs:/data swarm-lab
```

## Run folders

Each run is a normal PyBotEvolver output folder, so the other commands work on it:

```bash
pybotevolver view runs/web/<run>
pybotevolver posteval runs/web/<run> --samples 200
```

## Adding a task or a robot

Tasks and robots are listed in `pybotevolver/web/tasks.py`. A robot is an entry with its size, speed
and arena limits. Each task names the robots that can do it, lists its settings for a robot, and has a
short function that turns them into sensors, an environment and an evaluation function. The page
builds its form from that list, so a new task needs no JavaScript, unless it has objects the
arena does not draw yet. `static/arena.js` draws the 2D view and `static/arena3d.js` the 3D one. In 3D, a new robot
looks like the simple one until you add a model to `MODELS` in that file.

The 3D view uses [three.js](https://threejs.org), kept in `static/three.js` so that the page still loads nothing from
the internet. The top of that file says how to update it. The browser fetches it only when somebody opens the 3D view.
