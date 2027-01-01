# Actuators

Actuators are listed in the robot's `actuators=(...)` block. Each one has a matching
network output that turns neuron activations (0 to 1) into commands.

## TwoWheelActuator

Drives the two wheels of a `DifferentialDriveRobot`, a `Thymio2Robot` or an `EPuck2Robot`. Network output: 2 neurons (left,
right). A neuron at 0 means full speed backwards, 0.5 means stop and 1 means full speed forwards.

| Key | Default | Meaning |
|---|---|---|
| `max_speed` | 0.1 (Thymio II: 0.166, e-puck2: 0.154) | Maximum wheel speed, m/s |
| `noise` | 0.05 | Each speed is multiplied by (1 + noise × a normal random number) every step |

## PreyPickerActuator

Picks up and drops prey. Network output: 1 neuron. Above 0.5 means *pick*, otherwise *drop*.

| Key | Default | Meaning |
|---|---|---|
| `max_pick_distance` | 0.1 | The closest free prey within this distance of the robot's body is picked |
| `stop_robot` | 1 | The robot stops for that step when it picks (and, in 2D, drops) a prey. Use `stop_robot=0` to keep moving. |

A pick fails 5% of the time. A robot carries one prey at a time. The prey moves with it.
In 2D a dropped prey is placed just in front of the robot. In 3D it stays where it was
released. Environments decide what happens to a prey dropped in the nest.

## RobotColorActuator

Sets the body colour, which `RobotRGBColorSensor` can see. Network output: 1 neuron,
where below 0.33 is black, below 0.66 green and the rest red.
With `MultiNeuronRobotColorNNOutput` (`num_colors=4` by default) one neuron per
colour is used and the highest wins. The colours are red, green, blue, light gray, dark gray and yellow.

## RobotRGBColorActuator

Sets the body colour channel by channel. Network output: one neuron per channel in
`mode` (default `rgb`).

## KilobotMotorActuator

Powers the two vibration motors of a `KilobotRobot`. Network output: 2 neurons (left, right), where
0 is off and 1 is full power. Both motors together walk forward. The left one alone turns the robot
left about its left rear leg, and the right one turns it right. It cannot go backwards.

| Key | Default | Meaning |
|---|---|---|
| `max_speed` | 0.01 | Speed with both motors at full power, m/s |
| `max_turn` | 45 | Turning speed with one motor at full power, degrees per second |
| `noise` | 0.05 | Multiplicative noise on the power of each motor |

## KilobotMessageActuator

Broadcasts numbers to the robots nearby, which hear them with a
[`KilobotNeighborSensor`](sensors.md#kilobotneighborsensor) at the next step. Network output: one
neuron per number. Nothing gives the numbers a meaning beforehand: training decides it.

| Key | Default | Meaning |
|---|---|---|
| `values` | 1 | Numbers per message, 1 to 9. Each is sent as one byte, as in the 9-byte messages of a real Kilobot. |

## MultirotorActuator

Flies a `MultirotorRobot` or a `CrazyflieRobot` (alias `FlightActuator`). Network output: 3 neurons for
forward speed, yaw rate and climb rate. 0.5 is "hold" for each.

| Key | Default | Meaning |
|---|---|---|
| `max_speed` | 0.2 (Crazyflie: 1) | Maximum forward or backward speed, m/s |
| `max_turn` | 90 | Maximum yaw rate, degrees per second |
| `max_climb` | 0.1 (Crazyflie: 1) | Maximum climb or descent rate, m/s |
| `noise` | 0.05 | Multiplicative noise on each command |

A `MultirotorRobot` moves at the commanded speeds at once. A `CrazyflieRobot` takes them as goals and
needs time to reach them.
