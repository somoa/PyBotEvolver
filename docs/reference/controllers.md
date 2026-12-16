# Controllers and networks

The `--controllers` section says how robots decide what to do each step. During evolution
it is almost always a neural network whose weights are the genome.

## NeuralNetworkController

```text
--controllers
    classname=NeuralNetworkController,
    network=(classname=CTRNNMultilayer, hiddennodes=5, inputs=auto, outputs=auto)
```

| Key | Meaning |
|---|---|
| `network` | The network type and its inputs and outputs (below). Default: a CTRNN with 5 hidden neurons, wired to every sensor and actuator. |
| `weights` | A fixed genome, e.g. `weights=(0.3,-1.2,...)`. Runs that controller without evolving it. |
| `javamath` | Use JBotEvolver's approximate exponential in the network |

Each step the controller reads every input, runs the network once and sends the outputs
to the actuators. Every robot has its own network state, but all robots of a world share
the same weights.

### Genome

The genome is the network's weights followed by any evolvable sensor parameters
(`evolvablerange`, `evolvableangle`). Genes are created around 0 (normal distribution,
standard deviation 2) and kept between −10 and 10.

## Networks

| Network | Genome length (I inputs, H hidden, O outputs) | Description |
|---|---|---|
| `CTRNNMultilayer` | (I+1)·H + H² + H + (H+1)·O | Continuous-time recurrent network: hidden neurons have memory, a time constant each and connections to each other. The default and the best choice for most tasks. |
| `MultilayerPerceptron` | (I+1)·H + (H+1)·O | Feed-forward network with one hidden layer, no memory. Aliases `MLP`, `MulitlayerPerceptron`. |
| `Perceptron` | (I+1)·O | Inputs straight to outputs |

| Key | Default | Applies to | Meaning |
|---|---|---|---|
| `hiddennodes` | 5 | CTRNN, MLP | Hidden neurons |
| `resetoutputs` | 0 | CTRNN | JBotEvolver's CTRNN adds the previous output activation to the new one, a known quirk that PyBotEvolver keeps for compatibility. `resetoutputs=1` turns it off. |
| `javamath` | 0 | all | Approximate exponential, as in JBotEvolver |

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
| `MultiNeuronRobotColorNNOutput` | `numberofcolors` | RobotColorActuator |
| `RobotRGBColorNNOutput` | 1 per channel | RobotRGBColorActuator |
| `MultirotorNNOutput` | 3 | MultirotorActuator |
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
