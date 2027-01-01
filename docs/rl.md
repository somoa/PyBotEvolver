# Deep reinforcement learning

Besides evolution, PyBotEvolver can train robot controllers with deep reinforcement
learning (RL): PPO, SAC, TD3 and the other algorithms of
[Stable-Baselines3](https://stable-baselines3.readthedocs.io), its own multi-group PPO,
or any library that speaks the Gymnasium or PettingZoo interfaces. Any experiment works:
the fitness function becomes the reward. Robots can be split into groups that each learn
their own controller, so heterogeneous swarms can be trained too.

Install the extras (Gymnasium, Stable-Baselines3, PyTorch and PettingZoo):

```bash
pip install -e ".[rl]"
```

## Quick start: phototaxis

`examples/phototaxis_rl.conf` is a robot with four light-sensing cones that has to drive
to a light placed at random in a walled arena:

```bash
pybotevolver train-rl examples/phototaxis_rl.conf          # about a minute on a laptop
pybotevolver view runs/phototaxis_rl --save phototaxis_rl.gif
pybotevolver posteval runs/phototaxis_rl --samples 100
```

The experiment is an ordinary one, with two differences:

```text
--controllers classname=PolicyController, network=(inputs=auto, outputs=auto),
    policy=(classname=SB3Policy, algorithm=PPO)

--rl trainer=sb3, algorithm=PPO, timesteps=300000, num_envs=32,
    hidden=64;64, learning_rate=0.0003,
    sb3=(n_steps=200, batch_size=1600, n_epochs=10, gamma=0.995, ent_coef=0.0)
```

`train-rl` also accepts experiments written for evolution: a `NeuralNetworkController`
becomes a single group of robots with the same network inputs and outputs, and its
network is replaced by the policy being trained. So `pybotevolver train-rl
examples/forage.conf` works as it is (with the default `--rl` settings).

## How it fits together

```text
               observations: network inputs (sensors), one row per robot
 ┌──────────────────────────────┐ ───────────────────────────────────────►┌──────────────┐
 │ RobotSimulation              │                                         │ policy being │
 │  W worlds x N robots         │ ◄───────────────────────────────────────│ trained      │
 │  other groups follow their   │   actions in [-1, 1]: network outputs   └──────────────┘
 │  own policies                │
 └──────────────────────────────┘ ── rewards: fitness gained during each step ──►
```

* **Observations** are the network inputs (`inputs=auto` or a list, exactly as for
  evolution). **Actions** are the network outputs in [-1, 1], turned into the [0, 1]
  values the actuators read (for a wheel: −1 full speed backwards, 1 full speed forwards).
* **Rewards** are the fitness gained during the step, so the rewards of an episode add up
  to the fitness that evolution would see, and every task written for evolution can be
  learned. See [Rewards](#rewards).
* Many worlds run side by side (`num_envs=32`), and every robot of a learning group in every
  world is one agent. The agents of a group share one policy, as robots share a genome in
  evolution. One simulation step gives `worlds x robots` transitions.
* Episodes have the experiment's `steps` and all end together. They are reported as
  *truncated* (a time limit), so the algorithms bootstrap from the value of the last state.

## Robot groups and heterogeneous swarms

A `PolicyController` splits the robots into groups, each with its own policy (see
[Controllers](reference/controllers.md#policycontroller-different-controllers-for-different-robots)).
Every group without a trained policy learns. `examples/heterogeneous_rl.conf` has two
seekers that are rewarded for reaching the light and two avoiders rewarded for keeping
away from it; both learn at once:

```text
--controllers classname=PolicyController, network=(inputs=auto, outputs=auto),
    groups=(
        seekers=(robots=0-1, color=red, reward=(classname=PhototaxisEvaluationFunction)),
        avoiders=(robots=rest, color=blue, reward=(classname=PhotophobiaEvaluationFunction))
    )

--rl trainer=multigroup, timesteps=2000000, num_envs=32
```

Groups can mix kinds of controller: one group can keep an evolved network
(`policy=(classname=NetworkPolicy, file=runs/evo/populations/population50.npz)`) or a
trained policy (`policy=(classname=SB3Policy, file=...)`) while another learns. Groups
that have a policy are not trained; `--rl learn=seekers;avoiders` names the learning
groups explicitly.

All robots of an experiment have the same body, sensors and actuators; groups differ in
what they do with them.

## Trainers

| `trainer=` | What it does | When to use it |
|---|---|---|
| `sb3` | One learning group with a Stable-Baselines3 algorithm (`algorithm=PPO`, `A2C`, `SAC`, `TD3`, `DDPG`, or `RecurrentPPO`, `TQC`, `TRPO`... with `pip install sb3-contrib`) | One group, or a homogeneous swarm |
| `multigroup` | PyBotEvolver's own PPO: every learning group at the same time, each with its own policy, in the same worlds | Heterogeneous swarms whose groups must adapt to each other |
| `alternating` | Stable-Baselines3 for every group, one group at a time for `rounds` rounds, while the others act with their current policies | Heterogeneous swarms with an algorithm other than PPO |
| `auto` (default) | `sb3` for one learning group, `multigroup` for more | |

## The `--rl` section

| Key | Default | Meaning |
|---|---|---|
| `trainer` | auto | See above |
| `algorithm` | PPO | Stable-Baselines3 algorithm (`sb3` and `alternating`) |
| `timesteps` | 100000 | Training length, in robot-steps of all learning groups |
| `num_envs` | 16 | Worlds simulated in parallel |
| `hidden` | 64;64 | Hidden layers of the policy and value networks |
| `activation` | tanh | tanh, relu or elu |
| `learning_rate`, `gamma` | algorithm default | Learning rate and discount factor |
| `sb3=(...)` | | Any other argument of the Stable-Baselines3 algorithm, e.g. `sb3=(n_steps=200, batch_size=1600, ent_coef=0.01)` |
| `ppo=(...)` | | Arguments of the `multigroup` trainer: `n_steps` (200), `batch_size` (4096), `n_epochs` (10), `gamma` (0.99), `gae_lambda` (0.95), `clip_range` (0.2), `ent_coef` (0), `vf_coef` (0.5), `log_std` (−0.5 initial log standard deviation), `normalize` (True: normalise observations) |
| `rounds` | 10 | Rounds of the `alternating` trainer |
| `learn` | groups with no trained policy | `;` list of the groups to train |
| `checkpoint` | 0 | Save the policies every this many timesteps |
| `tensorboard` | | Sub-folder for TensorBoard logs (Stable-Baselines3 trainers) |
| `seed` | `--random-seed` | Seeds the episodes and the networks |
| `policy` | MlpPolicy | Stable-Baselines3 policy (MlpLstmPolicy for RecurrentPPO) |

From the command line, `--timesteps`, `--worlds`, `--trainer`, `--seed` and `--output`
override the file, and `--set "--rl +key=value"` changes anything else.

## Output folder

| File | Content |
|---|---|
| `_arguments.conf` | The experiment as trained |
| `_policy.conf` | The experiment with every trained group pointing at its policy file. `view`, `posteval` and `info` use it when given the folder. |
| `policies/<group>.zip` or `.pt` | The trained policies (`checkpoints/` holds the periodic copies) |
| `_rl.log` | One line per episode: timesteps, episode, mean and best fitness over the worlds, mean return of each group |

Plot the learning curve with:

```python
import numpy as np, matplotlib.pyplot as plt
log = np.loadtxt("runs/phototaxis_rl/_rl.log", comments="#")
plt.plot(log[:, 0], log[:, 2]); plt.xlabel("timesteps"); plt.ylabel("fitness"); plt.show()
```

## Rewards

Each group's reward comes from an evaluation function: the group's `reward=(...)` or the
experiment's `--evaluation`.

| Key (in `reward=(...)`) | Default | Meaning |
|---|---|---|
| `classname` | the `--evaluation` | An evaluation function (its own keys go alongside), or a reward class |
| `mode` | delta | `delta`: fitness gained in each step. `final`: nothing until the last step, then the whole fitness (for tasks where only the end counts) |
| `sharing` | auto | `team`: every robot gets the gain of its world's fitness. `robot`: each robot gets the gain of its own fitness, for evaluation functions that score robots separately (`robot_fitness()`, e.g. the phototaxis functions). `auto`: `robot` when possible. |
| `scale` | 1 | Multiplies the reward |

Fitness functions that only count rare events (such as prey delivered) give sparse
rewards, which RL finds hard at first. Shaped functions, such as
`SimpleForagingEvaluationFunction` or the phototaxis functions, learn faster.

A reward class of your own subclasses `pybotevolver.rl.rewards.RewardFunction` and
registers under the kind `"reward"`:

```python
import numpy as np
from pybotevolver.registry import register
from pybotevolver.rl.rewards import RewardFunction

@register("reward")
class StayStillReward(RewardFunction):
    def rewards(self, last_step):
        w = self.simulator.world
        speed = np.abs(w.wheel[:, self.group.index]).sum(-1)   # (worlds, group robots)
        return -speed * self.scale
```

## From Python

The same training as `pybotevolver train-rl`, from Python:

```python
import pybotevolver as pb

result = pb.train("examples/phototaxis_rl.conf", timesteps=300_000, output="runs/phototaxis_rl")
print(result.evaluate(episodes=100).mean())
result.plot()
```

`result.model` is the trained model. [Python API](python-api.md#train) has the other arguments and results. An experiment without an
`--rl` section, written for evolution, can learn too: `pb.train(cfg, method="rl")`.

### With Gymnasium

`import pybotevolver.rl` tells Gymnasium about these tasks:

| Task | The robots must |
|---|---|
| `pybotevolver/Phototaxis-v0` | Drive to a light (1 robot) |
| `pybotevolver/Aggregation-v0` | Gather (5 robots) |
| `pybotevolver/Foraging-v0` | Find prey and carry it to the nest (3 robots) |
| `pybotevolver/Experiment-v0` | Do any experiment of yours: `experiment="my.conf"`, or an [`Experiment`](python-api.md#write-an-experiment-in-python) |

```python
import gymnasium as gym
import pybotevolver.rl

env = gym.make("pybotevolver/Phototaxis-v0", render_mode="rgb_array")
observation, info = env.reset(seed=1)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
picture = env.render()                      # (height, width, 3)

envs = gym.make_vec("pybotevolver/Aggregation-v0", num_envs=64, num_robots=8)
observations, infos = envs.reset(seed=1)    # (64, values)
```

`make_vec` simulates all worlds together, which is far faster than many copies of `make`. All three `autoreset_mode`s of
Gymnasium work. One agent controls all the robots of a world: it gets their inputs, and gives their outputs, one robot after
the other.

### With Stable-Baselines3

Here every robot is an agent of its own, and all of them share one policy:

```python
from stable_baselines3 import PPO
from pybotevolver import load_config
from pybotevolver.rl import RobotVecEnv

cfg = load_config("examples/phototaxis_rl.conf")
env = RobotVecEnv(cfg, num_worlds=32)                 # 32 worlds x 1 robot = 32 environments
model = PPO("MlpPolicy", env, n_steps=200, batch_size=1600, verbose=1)
model.learn(total_timesteps=300_000)
model.save("phototaxis_ppo.zip")
```

### All the classes

Each takes an experiment or the name of its file.

| Class | Interface | Use |
|---|---|---|
| `RobotSimulation` | `reset(seed)`, `step({group: actions})` with Gymnasium's results, as arrays (worlds, robots, ...) for each group | The engine below the others; NumPy only |
| `RobotVecEnv` | Stable-Baselines3 `VecEnv`, one group | Fast training with Stable-Baselines3 |
| `RobotEnv` | `gymnasium.Env`, one world | Any single-agent library. One agent controls all robots of a group (their inputs and outputs one after the other) |
| `RobotVectorEnv` | Gymnasium `VectorEnv`, `num_envs` worlds | Libraries that train on many environments at once |
| `RobotParallelEnv` | PettingZoo `ParallelEnv`, one world | Multi-agent libraries; one agent per robot, named `<group>_<robot>` |
| `MultiGroupPPO` | `learn(timesteps)`, `save(group, path)` | Simultaneous training of several groups |

The other groups of an environment follow their policies. To let a group act with a model
that is being trained elsewhere, call
`simulation.set_policy(group, SB3Policy.from_model(model, ...))` or
`TorchPolicy.from_module(module, ...)`.

## Evolution or deep RL?

`pybotevolver compare` trains both many times and tells you which is better on your task. See
[Comparing methods](comparison.md).

## Tips

* More worlds (`num_envs`) give more experience per step and are nearly free up to a few dozen;
  scale `batch_size` and `n_steps` with them.
* Policies have no memory, unlike CTRNNs. For tasks that need memory, try
  `algorithm=RecurrentPPO` (sb3-contrib).
* Sensor readings lie in [0, 1] for most sensors. The `multigroup` trainer normalises
  observations itself; with Stable-Baselines3 you can wrap the environment in
  `VecNormalize` from Python.
* Training runs on the CPU; a GPU helps little with networks this small.
