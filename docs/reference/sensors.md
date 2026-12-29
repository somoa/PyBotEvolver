# Sensors

Sensors are listed in the robot's `sensors=(...)` block. Each gives the network one or
more values, usually between 0 and 1. `pybotevolver info` shows how many values each
sensor contributes.

```text
sensors=(
    NestSensor_1=(classname=NestSensor, range=2, numbersensors=4, id=1),
    PreyCarriedSensor_2=(classname=PreyCarriedSensor, id=2)
)
```

Every sensor takes an `id`, which explicit network inputs use to refer to it.

## Cone sensors

`LightTypeSensor`, `PreySensor`, `NestSensor`, `TeamNestSensor`, `RobotSensor`,
`RobotRGBColorSensor`, `WallRaySensor` and the 3D `ObstacleSensor` are made of
*cones* around the robot. Each cone gives one value:

```text
value = (range − distance) / range     for the closest target inside the cone
value = 0                               if no target is inside the cone and within range
```

So a value near 1 means "something very close in that direction" and 0 means "nothing".

| Key | Default | Meaning |
|---|---|---|
| `numbersensors` | 1 | Number of cones, spread evenly around the robot starting at the front and going counter-clockwise (4 cones → front, left, back, right) |
| `range` | 1.0 | How far a cone sees, in metres |
| `angle` | 90 | Opening of each cone, in degrees |
| `elevations` | (0) | 3D only: one cone per azimuth and per elevation in degrees, e.g. `(-50,0,50)`. `WallRaySensor` and `RobotRGBColorSensor` ignore it, because they only look at the world from above. See [3D worlds](../3d.md#sensors-in-3d). |
| `evolvablerange` | off | Let evolution tune the range (one extra gene, scaled to between 0 and `range`) |
| `evolvableangle` | off | Let evolution tune the opening (one extra gene) |
| `evolvable` | off | Both of the above |
| `eyes` | off | Two cones at ±`eyesangle` (default 15°) instead of `numbersensors` |
| `eyesfront&back` | off | Two cones, front and back |
| `epucksensorsposition` | off | Four cones at 17°, 90°, 270° and 343° |
| `forcesensorposition` | | A single cone at this angle (degrees) |

### LightTypeSensor

Senses light poles (see `DoubleLightPoleEnvironment`).

### PreySensor

Senses prey that nobody is carrying. Alias `SimplePreySensor`.

### NestSensor

Senses the centre of each nest. Alias `SimpleNestSensor`.

### TeamNestSensor

Senses only one team's nest. `nest=self` (default) senses the robot's own team's nest,
`nest=enemy` the other team's.

### RobotSensor

Senses the other robots.

### TeamRobotSensor

Senses the robots of one team: `team=own` (default) for team mates, `team=other` for all the others.
In a [`PredatorPreyEnvironment`](environments.md#predatorpreyenvironment) the teams are the predators and the prey.

### RobotRGBColorSensor

Senses other robots and their body colour, with 5% noise. For each cone it gives the
closeness value and then, for each colour channel in `mode`, the colour of the closest
robot.

| Key | Default | Meaning |
|---|---|---|
| `mode` | r | Which channels to report: any combination of r, g and b |

Values: `numbersensors × (1 + number of channels)`.

### WallRaySensor

Measures the distance to walls by casting rays inside each cone. A cone's value is
the average over its rays of `(range − d) / range`.

| Key | Default | Meaning |
|---|---|---|
| `numberofrays` | 7 | Rays per cone (made odd) |
| `cutoffangle` | 90 | Rays hitting a wall at a shallower angle than this are ignored |

Ray casting is the slowest sensor, so use few rays and cones when you can.

## Thymio II sensors

Made for [`Thymio2Robot`](robots.md#thymio2robot). 2D only.

### ThymioProximitySensor

The seven infrared sensors around a Thymio II, in the order of the real robot's
`prox.horizontal`: front left, front middle-left, front middle, front middle-right, front right,
back left, back right. Each sees walls, other robots and prey that nobody carries, and gives
`(range − distance) / range` for the closest one, measured from the sensor. The real robot reports
raw infrared intensities, which are not linear in the distance; [exported programs](../real-robots.md)
convert them.

| Key | Default | Meaning |
|---|---|---|
| `range` | 0.14 | How far each sensor sees, in metres |
| `angle` | 30 | Opening of each sensor, in degrees |
| `numberofrays` | 5 | Rays per sensor (made odd, at least 3) |

`evolvablerange`, `evolvableangle` and `evolvable` work as for the cone sensors.

### ThymioGroundSensor

The two sensors under the front of the robot (left, right). Each gives 1 while it is over a nest and 0
elsewhere, as if the nest were painted on the floor.

## e-puck2 sensors

Made for [`EPuck2Robot`](robots.md#epuck2robot). 2D only. The first two work like `ThymioProximitySensor`,
with the same keys: rays that see walls, other robots and free prey, and give
`(range − distance) / range`.

| Sensor | Values | Default `range` | Default `angle` | Meaning |
|---|---|---|---|---|
| `EPuckProximitySensor` | 8 | 0.06 | 30 | The infrared sensors, in the order of the real robot's `prox0` to `prox7`: clockwise from the front right (−18°, −45°, −90°, −142°) round the back to the front left (142°, 90°, 45°, 18°) |
| `EPuckDistanceSensor` | 1 | 2.0 | 25 | The long-range distance sensor at the front |

### EPuckLightSensor

Which side the light comes from (alias `EPuck2LightSensor`). The real robot's eight infrared sensors also
measure the light that falls on them, and this sensor compares them. Values: 8, in the order of
`EPuckProximitySensor`: 1 for the sensor that gets the most light, 0 for the one that gets the least, and
all 0 when no light is in range. It tells the direction of the light, not how far it is.

| Key | Default | Meaning |
|---|---|---|
| `range` | 2.0 | How far away a light can be seen, in metres |

## Kilobot sensors

Made for [`KilobotRobot`](robots.md#kilobotrobot). 2D only. Neither can tell directions, as on the real robot.

### KilobotLightSensor

How bright the closest light is: `(range − distance) / range`, wherever it is. The sensor sits near
the left edge of the body, so the reading changes a little as the robot turns.

| Key | Default | Meaning |
|---|---|---|
| `range` | 1.0 | How far away a light can be seen, in metres |
| `change` | 0 | Above 0, adds a second value: how much brighter it is than this many seconds ago, from −1 to 1. 1 is the gain of walking straight to the light. It makes finding a light much easier to learn. |

### KilobotNeighborSensor

What the robot learns from the messages it hears (alias `KilobotNeighbourSensor`). Values: the
closeness `(range − distance) / range` of the closest robot heard, the number of robots heard
divided by `crowd` (at most 1), and then `messagevalues` numbers from the closest robot's message.

| Key | Default | Meaning |
|---|---|---|
| `range` | 0.1 | Communication range between the centres of two robots, in metres |
| `messagevalues` | 0 | Numbers to read from the message. Needs a [`KilobotMessageActuator`](actuators.md#kilobotmessageactuator) that sends at least as many. |
| `crowd` | 10 | Number of robots heard that reads as 1 |
| `noise` | 0.002 | Standard deviation of the measured distance, in metres |
| `loss` | 0 | Chance that a message is lost, from 0 to 1 |

## Crazyflie sensors

Made for [`CrazyflieRobot`](robots.md#crazyflierobot). 3D only.

### CrazyflieRangerSensor

The laser distance sensors of two add-on boards of the real robot: front, back, left, right and up
(Multi-ranger deck), then down (Flow deck). They see the floor, the ceiling, the boundary, obstacles,
other robots and prey that nobody carries, and tilt with the robot. Each gives
`(range − distance) / range`, measured from the centre of the robot.

| Key | Default | Meaning |
|---|---|---|
| `range` | 4 | How far each sensor sees, in metres |
| `angle` | 27 | Opening of each sensor, in degrees. The floor, ceiling and boundary are measured along its middle only. |

### CrazyflieVelocitySensor

The robot's own speed forward, to its left and upward, divided by `maxspeed` (1 m/s) and kept between
−1 and 1.

## Other sensors

| Sensor | Values | Meaning |
|---|---|---|
| `PreyCarriedSensor` | 1 | 1 while the robot carries a prey, else 0 |
| `InNestSensor` | 1 | 1 while the robot is inside a nest, else 0 |
| `CompassSensor` | 1 | Heading, from 0 (facing +x) to 1 (a full turn) |
| `PositionSensor` | 2 | x and y. Through the default network input they are scaled to 0 to 1 with the environment's `width` and `height`. |
| `RobotHeadingSensor` | 2 | The forward and the leftward part of the average heading of the robots within `range` (default 1), seen from the robot, from −1 to 1. (1, 0): they face the same way as the robot. (0, 0): nobody around, or they face all ways. `noise` (default 0) is the standard deviation of the error in each heading, in degrees. |
| `NearRobotSensor` | 1 | 1 while another robot is within `range` (default 1). With `turnoff=1` (default) it switches off for good the first time the robot loses contact. |
| `DoubleParameterSensor` | 1 | A constant `value`, useful to tell the network which variant of a task it faces |

## 3D-only sensors

| Sensor | Values | Meaning |
|---|---|---|
| `ObstacleSensor` | cones × elevations | Cone sensor for spherical obstacles. The distance is measured to the obstacle's surface, and large obstacles are seen across a wider angle. Alias `Obstacle3DSensor`. |
| `AltitudeSensor` | 2 | Closeness to the floor and to the ceiling: `(range − gap) / range`, 0 when farther than `range` (default 1) |

## How readings reach the network

With `inputs=auto`, every sensor is connected in the order it is listed, and all its
values are used. See [Controllers](controllers.md#inputs-and-outputs) to pick inputs
explicitly.
