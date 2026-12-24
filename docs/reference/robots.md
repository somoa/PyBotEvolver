# Robots

The `--robots` section describes the robots of one world. All robots in a world are
identical and run the same controller (a homogeneous swarm).

```text
--robots classname=DifferentialDriveRobot, numberofrobots=5, sensors=(...), actuators=(...)
```

## Parameters common to all robots

| Key | Default | Meaning |
|---|---|---|
| `numberofrobots` | 1 | Robots per world |
| `variablenumber` | off | Each sample uses a random number of robots between 1 and `numberofrobots` |
| `randomizenumber` | | Comma list of possible counts, one picked per sample, e.g. `randomizenumber=(3,5,8)` |
| `randomize` | 0 | Adds a random offset in [-randomize, +randomize] to the number of robots |
| `radius` / `diameter` | 0.05 / 0.1 | Body size in metres (`diameter` wins if both are given) |
| `x`, `y` | 0, 0 | Start position. Robots that overlap at the start are pushed apart. 3D environments place robots themselves. |
| `orientation` | 0 | Start heading in degrees (0 = facing +x, counter-clockwise) |
| `color` | black | Body colour: black, blue, cyan, gray, darkgray, lightgray, green, magenta, orange, pink, red, white, yellow |
| `team` | 1 | Team number, used by `TeamNestSensor` and `TwoNestForageEnvironment` |
| `ignorerobottorobotcollisions` | off | Robots still push each other, but such contacts do not count as collisions |
| `specialwallcollisions` | off | Halve the wheel speeds of a robot touching a wall |
| `ignoredisabledsensors` | off | Only update sensors that are connected to the network |
| `sensors` | | Nested list of [sensors](sensors.md) |
| `actuators` | | Nested list of [actuators](actuators.md) |

The number of robots that are active can change between samples (with the options above).
Inactive robots are removed from the world for that sample.

## DifferentialDriveRobot

A round ground robot with two wheels, similar to an e-puck. Use it with
[`TwoWheelActuator`](actuators.md#twowheelactuator).

| Key | Default | Meaning |
|---|---|---|
| `distancewheels` | the diameter | Distance between the wheels, which sets how fast it turns |
| `axleoffset` | 0 | How far the wheels sit behind the centre of the body |

Each step the robot moves by `dt × (left + right) / 2` along its heading and turns by
`dt × (right − left) / distancewheels` radians.

## Thymio2Robot

A [Thymio II](https://www.thymio.org) (aliases `Thymio2`, `ThymioRobot`, `Thymio`). It works like
`DifferentialDriveRobot`, with the size and speed of the real robot, and needs a 2D environment.
List its sensors and actuators as for any other robot:

```text
--robots
    classname=Thymio2Robot,
    sensors=(
        ThymioProximitySensor_1=(classname=ThymioProximitySensor, id=1),
        ThymioGroundSensor_2=(classname=ThymioGroundSensor, id=2)
    ),
    actuators=(
        TwoWheelActuator_1=(classname=TwoWheelActuator, id=1)
    )
```

| Key | Default | Meaning |
|---|---|---|
| `radius` | 0.055 | Body radius in metres (the robot is 11 cm wide) |
| `distancewheels` | 0.094 | Distance between the wheels |
| `axleoffset` | 0.025 | How far the wheels sit behind the centre of the body. The robot turns about its wheels, so its nose swings. |

[`TwoWheelActuator`](actuators.md#twowheelactuator) drives it at up to 0.166 m/s by default. Its own
sensors are [`ThymioProximitySensor` and `ThymioGroundSensor`](sensors.md#thymio-ii-sensors). For the
coloured top light, use `RobotRGBColorActuator`. The dimensions come from the Thymio II model of the
[Enki](https://github.com/enki-community/enki) simulator.

The body is a disc, a little rounder than the real robot. The buttons, microphone, accelerometer
and infrared messages between robots are not modelled, and the real robot has no counterpart of
sensors such as `LightTypeSensor` or `NestSensor`. See `examples/thymio.conf`, and
[Real robots](../real-robots.md) to run a trained controller on the real robot.

## EPuck2Robot

An [e-puck2](https://www.gctronic.com/doc/index.php/e-puck2) (aliases `EPuck2`, `EPuckRobot`,
`EPuck`). It works like `DifferentialDriveRobot`, with the size and speed of the real robot, and
needs a 2D environment.

```text
--robots
    classname=EPuck2Robot,
    numberofrobots=5,
    sensors=(
        EPuckProximitySensor_1=(classname=EPuckProximitySensor, id=1),
        EPuckDistanceSensor_2=(classname=EPuckDistanceSensor, id=2)
    ),
    actuators=(
        TwoWheelActuator_1=(classname=TwoWheelActuator, id=1)
    )
```

| Key | Default | Meaning |
|---|---|---|
| `radius` | 0.035 | Body radius in metres |
| `distancewheels` | 0.053 | Distance between the wheels |

[`TwoWheelActuator`](actuators.md#twowheelactuator) drives it at up to 0.154 m/s by default. The
real robot's standard program stops at 0.142 m/s, so use `maxspeed=0.14` for controllers that will run on it. Its own
sensors are [`EPuckProximitySensor`, `EPuckDistanceSensor` and `EPuckLightSensor`](sensors.md#e-puck2-sensors). For the
coloured lights, use `RobotRGBColorActuator`. Size, speed and sensor ranges are GCtronic's; the
places of the infrared sensors come from the [Enki](https://github.com/enki-community/enki)
simulator. The camera, microphones, accelerometer and ground sensor extension are not modelled.
See `examples/epuck2.conf`, and [Real robots](../real-robots.md) to run a trained controller on the real robot.

## KilobotRobot

A [Kilobot](https://en.wikipedia.org/wiki/Kilobot) (alias `Kilobot`), a 3.3 cm robot made for very
large swarms. It stands on three stiff legs and is pushed along by two vibration motors, so it is
slow (1 cm/s) and cannot go backwards. It needs a 2D environment, and
[`KilobotMotorActuator`](actuators.md#kilobotmotoractuator) instead of `TwoWheelActuator`.

```text
--robots
    classname=KilobotRobot,
    numberofrobots=50,
    sensors=(
        KilobotLightSensor_1=(classname=KilobotLightSensor, change=1, id=1),
        KilobotNeighborSensor_2=(classname=KilobotNeighborSensor, messagevalues=1, id=2)
    ),
    actuators=(
        KilobotMotorActuator_1=(classname=KilobotMotorActuator, id=1),
        KilobotMessageActuator_2=(classname=KilobotMessageActuator, values=1, id=2)
    )
```

| Key | Default | Meaning |
|---|---|---|
| `radius` | 0.0165 | Body radius in metres |
| `distancewheels` | 0.025 | Distance between the two rear legs |
| `axleoffset` | 0.0092 | How far the rear legs sit behind the centre of the body |

A real Kilobot knows only the ambient light and the distance to the robots it hears, never a
direction: see [Kilobot sensors](sensors.md#kilobot-sensors). Sensors such as `RobotSensor` tell it
more than the real robot can know. For its coloured light, use `RobotRGBColorActuator`.

Use small arenas (under a metre) and long trials: crossing 50 cm takes 50 seconds, or 500 steps.
Speeds and ranges come from Rubenstein et al., "Kilobot: A low cost scalable robot system for
collective behaviors" (ICRA 2012), and the body from the
[ARGoS](https://github.com/ilpincy/argos3-kilobot) simulator. Real Kilobots also differ from each
other in how straight they walk, which is not modelled. See `examples/kilobot.conf`.

## MultirotorRobot

A flying robot with a spherical body (aliases `DroneRobot`, `QuadcopterRobot`). It needs
a [3D environment](environments.md#3d-environments). Use it with
[`MultirotorActuator`](actuators.md#multirotoractuator).

| Key | Default | Meaning |
|---|---|---|
| `radius` | 0.1 | Body radius in metres |
| `z` | 1.0 | Start height, used when the environment does not place robots itself |

Each step it turns by its yaw rate, moves forward along its heading and climbs or
descends by its climb rate. It has no inertia: commands take effect at the next step.
See [3D worlds](../3d.md).

## CrazyflieRobot

A [Crazyflie 2.1](https://www.bitcraze.io/products/crazyflie-2-1-plus/) (aliases `Crazyflie`,
`Crazyflie21Robot`), a 29 g quadcopter that fits in a hand. It needs a
[3D environment](environments.md#3d-environments) and is flown with
[`MultirotorActuator`](actuators.md#multirotoractuator), like `MultirotorRobot`.

```text
--robots
    classname=CrazyflieRobot,
    numberofrobots=3,
    sensors=(
        CrazyflieRangerSensor_1=(classname=CrazyflieRangerSensor, id=1),
        CrazyflieVelocitySensor_2=(classname=CrazyflieVelocitySensor, id=2)
    ),
    actuators=(
        MultirotorActuator_1=(classname=MultirotorActuator, id=1)
    )
```

| Key | Default | Meaning |
|---|---|---|
| `radius` | 0.07 | Body radius in metres, out to the propeller tips |
| `mass` | 0.029 | Mass in kg, below 0.049. Add the weight of decks: the real robot carries up to 15 g. |
| `downwash` | off | `downwash=1` lets robots push down those flying below them with the air from their rotors |

Unlike `MultirotorRobot`, it has flight dynamics:

* It is a rigid body with four motors, gravity, rotor drag and a motor lag of 0.072 s.
* A copy of the firmware's flight controller flies it. The network asks for a forward speed, a yaw
  rate and a climb rate, and the controller tilts the body (up to 20°) and sets the motors.
* It takes about 0.5 s to reach 1 m/s, and about 25 cm to stop from there.
* When it hits something it loses its speed in that direction, but it does not tumble or break.
* After pushing down on the floor it needs about a second to take off again.

The physics runs in steps of 2 ms inside each simulation step, which makes the robot slower to simulate
than `MultirotorRobot` (about 4 times in `examples/crazyflie.conf`).

With `downwash=1`, a robot flying below another loses thrust: about 35% at 13 cm, 16% at 30 cm and 7% at
60 cm when it is straight below, and almost nothing once it is 13 cm to the side. It sinks 15 to 30 cm
before its controller recovers, and off centre it is also tilted. The jet's shape and the loss are fitted
to [measurements with Crazyflies](https://arxiv.org/abs/2507.09463). The pushes of several robots are
added up, the jet reaches the lower robot at once and is not bent by the upper robot's motion, and the
upper robot feels nothing. Turn it on for swarms that fly above each other.

Its own sensors are [`CrazyflieRangerSensor` and `CrazyflieVelocitySensor`](sensors.md#crazyflie-sensors).
The flight controller knows the robot's exact speed and attitude; the real robot has to estimate them,
which needs a Flow deck or a positioning system. Also not modelled: the battery running down and the extra
lift near the floor. A carried prey weighs nothing.

Mass, arm length, thrust and controller gains come from the
[Crazyflie firmware](https://github.com/bitcraze/crazyflie-firmware), the inertia from
[Luis and Le Ny](https://arxiv.org/abs/1608.05786), the motor lag from
[Eschmann et al.](https://arxiv.org/abs/2404.07837) and the drag from
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones). The inertia and the drag were
measured on the older Crazyflie 2.0. See `examples/crazyflie.conf`.

## Collisions

Robots are pushed apart when their bodies overlap, and also pushed out of walls, and in 3D
out of obstacles, the floor and the ceiling. A robot that touched anything in a step has
its *collided* flag set. Some environments and fitness functions use it, for example to
make robots drop their prey or to penalise crashes. In 2D, robots also push prey.
