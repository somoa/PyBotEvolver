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
sensors such as `LightTypeSensor` or `NestSensor`. See `examples/thymio.conf`.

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

## Collisions

Robots are pushed apart when their bodies overlap, and also pushed out of walls, and in 3D
out of obstacles, the floor and the ceiling. A robot that touched anything in a step has
its *collided* flag set. Some environments and fitness functions use it, for example to
make robots drop their prey or to penalise crashes. In 2D, robots also push prey.
