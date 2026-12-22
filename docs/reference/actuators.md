# Actuators

Actuators are listed in the robot's `actuators=(...)` block. Each one has a matching
network output that turns neuron activations (0 to 1) into commands.

## TwoWheelActuator

Drives the two wheels of a `DifferentialDriveRobot` or a `Thymio2Robot`. Network output: 2 neurons (left,
right). A neuron at 0 means full speed backwards, 0.5 means stop and 1 means full speed forwards.

| Key | Default | Meaning |
|---|---|---|
| `maxspeed` | 0.1 (Thymio II: 0.166) | Maximum wheel speed, m/s |
| `noise` | 0.05 | Each speed is multiplied by (1 + noise × a normal random number) every step |

## PreyPickerActuator

Picks up and drops prey. Network output: 1 neuron. Above 0.5 means *pick*, otherwise *drop*.

| Key | Default | Meaning |
|---|---|---|
| `maxpickdistance` | 0.1 | The closest free prey within this distance of the robot's body is picked |
| `stoprobot` | 1 | The robot stops for that step when it picks (and, in 2D, drops) a prey. Use `stoprobot=0` to keep moving. |

A pick fails 5% of the time. A robot carries one prey at a time. The prey moves with it.
In 2D a dropped prey is placed just in front of the robot. In 3D it stays where it was
released. Environments decide what happens to a prey dropped in the nest.

## RobotColorActuator

Sets the body colour, which `RobotRGBColorSensor` can see. Network output: 1 neuron,
where below 0.33 is black, below 0.66 green and the rest red.
With `MultiNeuronRobotColorNNOutput` (`numberofcolors=4` by default) one neuron per
colour is used and the highest wins. The colours are red, green, blue, light gray, dark gray and yellow.

## RobotRGBColorActuator

Sets the body colour channel by channel. Network output: one neuron per channel in
`mode` (default `rgb`).

## MultirotorActuator

Flies a `MultirotorRobot` (alias `FlightActuator`). Network output: 3 neurons for
forward speed, yaw rate and climb rate. 0.5 is "hold" for each.

| Key | Default | Meaning |
|---|---|---|
| `maxspeed` | 0.2 | Maximum forward or backward speed, m/s |
| `maxturn` | 90 | Maximum yaw rate, degrees per second |
| `maxclimb` | 0.1 | Maximum climb or descent rate, m/s |
| `noise` | 0.05 | Multiplicative noise on each command |
