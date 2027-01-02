# Controllers and networks

The `--controllers` section says how robots decide what to do each step. During evolution
it is almost always a neural network whose weights are the genome.

## NeuralNetworkController

```text
--controllers
    classname=NeuralNetworkController,
    network=(classname=CTRNNMultilayer, hidden_nodes=5, inputs=auto, outputs=auto)
```

| Key | Meaning |
|---|---|
| `network` | The network type and its inputs and outputs (below). Default: a CTRNN with 5 hidden neurons, wired to every sensor and actuator. |
| `weights` | A fixed genome, e.g. `weights=(0.3,-1.2,...)`. Runs that controller without evolving it. |
| `java_math` | Use JBotEvolver's approximate exponential in the network |

Each step the controller reads every input, runs the network once and sends the outputs
to the actuators. Every robot has its own network state, but all robots of a world share
the same weights.

### Genome

The genome is the network's weights followed by any evolvable sensor parameters
(`evolvable_range`, `evolvable_angle`). Genes are created around 0 (normal distribution,
standard deviation 2) and kept between −10 and 10.

## Networks

| Network | Genome length (I inputs, H hidden, O outputs) | Description |
|---|---|---|
| `CTRNNMultilayer` | (I+1)·H + H² + H + (H+1)·O | Continuous-time recurrent network: hidden neurons have memory, a time constant each and connections to each other. The default and the best choice for most tasks. |
| `MultilayerPerceptron` | (I+1)·H + (H+1)·O | Feed-forward network with one hidden layer, no memory. Aliases `MLP`, `MulitlayerPerceptron`. |
| `Perceptron` | (I+1)·O | Inputs straight to outputs |
| `GraphNetwork` | (H+O)·(1+I+H+O) | Any connections among up to H hidden neurons, inputs and outputs. A weight of exactly 0 is no connection. Made for [NEAT](../cmaes-neat.md#neat), which decides which ones exist. For other algorithms it is a fully connected recurrent network. |

| Key | Default | Applies to | Meaning |
|---|---|---|---|
| `hidden_nodes` | 5 (10 for GraphNetwork) | CTRNN, MLP, GraphNetwork | Hidden neurons. In a GraphNetwork, the most it can have. |
| `reset_outputs` | 0 | CTRNN | JBotEvolver's CTRNN adds the previous output activation to the new one, a known quirk that PyBotEvolver keeps for compatibility. `reset_outputs=1` turns it off. |
| `java_math` | 0 | all | Approximate exponential, as in JBotEvolver |

All outputs pass through a sigmoid and lie between 0 and 1.

## Inputs and outputs

`inputs=auto` and `outputs=auto` connect every sensor and actuator in the order they are
listed. To choose, list them explicitly and refer to components by `id`:

```text
network=(
    classname=CTRNNMultilayer,
    inputs=(
        NestInput=(classname=SensorNNInput, id=2),
        PreyInput=(classname=SensorNNInput, id=3)
    ),
    outputs=(
        TwoWheelNNOutput=(classname=TwoWheelNNOutput, id=1)
    )
)
```

| Input | Meaning |
|---|---|
| `SensorNNInput` | All values of the sensor with that `id`. Unknown `...NNInput` class names from JBotEvolver files fall back to this. |
| `PositionNNInput` | A `PositionSensor`'s x and y, scaled to 0 to 1 |

| Output | Neurons | Actuator |
|---|---|---|
| `TwoWheelNNOutput` | 2 | TwoWheelActuator |
| `PreyPickerNNOutput` | 1 | PreyPickerActuator |
| `RobotColorNNOutput` | 1 | RobotColorActuator |
| `MultiNeuronRobotColorNNOutput` | `num_colors` | RobotColorActuator |
| `RobotRGBColorNNOutput` | 1 per channel | RobotRGBColorActuator |
| `MultirotorNNOutput` | 3 | MultirotorActuator |
| `KilobotMotorNNOutput` | 2 | KilobotMotorActuator |
| `KilobotMessageNNOutput` | `values` | KilobotMessageActuator |
| `FixedNNOutput` | same as the wrapped output | Feeds a constant `value` to another output, which then takes no part in evolution |

A fixed output wraps the real one:

```text
outputs=(
    TwoWheelNNOutput=(id=1),
    PickerFixedNNOutput=(classname=FixedNNOutput, value=1, PreyPickerNNOutput=(id=2))
)
```

## Other controllers

| Controller | Description |
|---|---|
| `DummyController` | Does nothing. Useful with environments that move robots themselves, or for tests. |
| `RandomRobotController` | Random wheel speeds every step. Useful to try out a new environment. |

## PolicyController: different controllers for different robots

`PolicyController` splits the robots into named **groups** and drives each group with its
own **policy**. All groups read the same network inputs and drive the same network
outputs, so every sensor and actuator works as with `NeuralNetworkController`.

```text
--controllers classname=PolicyController, network=(inputs=auto, outputs=auto),
    groups=(
        leaders=(robots=0-1, color=red, policy=(classname=SB3Policy, file=policies/leaders.zip)),
        followers=(robots=rest, color=blue, policy=(classname=NetworkPolicy, network=(classname=CTRNNMultilayer)))
    )
```

Without `groups`, all robots form one group called `all`, and `policy=(...)` goes at the
top level.

| Group key | Meaning |
|---|---|
| `robots` | Which robots (the same in every world): `all`, `rest` (robots no earlier group took), an index `3`, a range `0-2`, `even`, `odd`, or a `;` list such as `0-1;4`. A robot can be in one group only; robots in no group stand still. |
| `policy` | The policy (below). Default: an `SB3Policy` waiting to be trained. |
| `color` | Body colour in the viewer, e.g. `red`, `blue`, `green` |
| `reward`, `learn` | Used by [reinforcement learning](../rl.md) |

| Policy | Description |
|---|---|
| `NetworkPolicy` | One of the networks above (`network=(classname=...)`). Weights from `weights=w1;w2;...`, from the best genome of a population file (`file=runs/x/populations/population40.npz`), or, with neither, evolved: a PolicyController is evolvable when any group has such a policy, and its genome is the genomes of those groups one after the other. This evolves heterogeneous swarms. |
| `SB3Policy` | A Stable-Baselines3 model: `file=...zip`, `algorithm=PPO` (or A2C, SAC, TD3, DDPG, RecurrentPPO, TQC...). `deterministic=0` samples actions. |
| `TorchPolicy` | A policy saved by PyBotEvolver's own multi-group PPO trainer (`file=...pt`) |
| `ConstantPolicy` | Always outputs `value` (default 0.5: wheels stopped) |
| `RandomPolicy` | Random outputs every step |

Files are found relative to the experiment file's folder. New policies register under the
kind `"policy"` (subclass `pybotevolver.controllers.policies.Policy`).
