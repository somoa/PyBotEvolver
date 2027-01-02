# Environments

The environment builds the world of each sample (nests, prey, walls, obstacles), places
the robots, updates the task's objects every step and keeps the statistics that fitness
functions use.

## Parameters common to all environments

| Key | Default | Meaning |
|---|---|---|
| `steps` | 100 | Steps per sample (× `time_delta`, 0.1 s by default) |
| `width`, `height` | 4, 4 | Size of the arena, used by `arena` and `PositionNNInput` |
| `arena` | off | Surround the arena with four walls |
| `wall_thickness` | 0.05 | Thickness of the `arena` walls |
| `walls` | | Extra walls as `cx,cy,w,h` groups separated by `;` or `|`, e.g. `walls=(0,1,2,0.1;0,-1,2,0.1)` |

Every sample starts from a random configuration drawn from its seed, so the same seed always
gives the same world.

## 2D environments

### EmptyEnvironment

Nothing but the robots (plus any `walls` or `arena`). Use it for aggregation, flocking
or wall-following tasks.

### ScatteredEnvironment

Nothing but the robots, each starting at a random place with a random heading. Use it for
tasks about the swarm itself, such as aggregation and coverage. `arena=1` adds walls.

| Key | Default | Meaning |
|---|---|---|
| `margin` | 0.3 | Keeps the robots this far from the edges |
| `start_radius` | 0 | Above 0, the robots start bunched up within this distance of the centre |

### RoundForageEnvironment

A nest at the centre and prey scattered in a ring around it. A prey dropped inside the
nest is counted (statistic `foraged`) and reappears at a random place in the ring.

| Key | Default | Meaning |
|---|---|---|
| `nest_limit` | 0.5 | Nest radius |
| `forage_limit` | 2.0 | Outer radius of the ring where prey appear |
| `forbidden_area` | 5.0 | Distance beyond which `SimpleForagingEvaluationFunction` penalises robots |
| `num_prey` | 20 | Number of prey |
| `start_spread` | 0 | Above 0, robots start at random places within this distance of the nest centre, with random headings. At 0 they all start at their `x`, `y`. |
| `prey_density` | | Prey per m² of the forage area, instead of `num_prey` |

With `num_prey=0` it is the classic "go to the nest" arena.

### TwoNestForageEnvironment

Two nests on the x axis, one for team 1 (left) and one for team 2 (right), with food
around them. Food delivered to a nest disappears and is counted in `foraged_a` or
`foraged_b`. A robot that collides drops its food, which reappears somewhere else.

| Key | Default | Meaning |
|---|---|---|
| `nest_distance` | 2.0 | Distance between the nest centres |
| `nest_limit` | 0.5 | Nest radius |
| `forage_limit` | 2.0 | Food appears within this radius of the centre, outside the nests |
| `amount_food` | 20 | Number of food items |
| `food_density` | | Food per m², instead of `amount_food` |

### GroupedPreyEnvironment

All prey sit together in one spot at some distance from the nest. A prey brought to the
nest is counted and goes back to the spot.

| Key | Default | Meaning |
|---|---|---|
| `nest_limit` | 0.5 | Nest radius |
| `amount_of_food` | 10 | Number of prey |
| `prey_min_distance`, `prey_max_distance` | 3, 5 | Distance range of the prey spot from the nest |
| `prey_angle` | random | Fixed direction of the spot, in radians |
| `prey_increase_distance` | off | Sample *k* of `total_samples` puts the spot progressively farther away |
| `total_samples` | 5 | Used with `prey_increase_distance` |
| `redeploy_prey` | off | When every prey has been collected, move the spot and start again |
| `redeploy_counter` | 0 | With `redeploy_prey`, how many deliveries before prey stop returning to the spot |
| `forbidden_area` | 5 | Half the arena size |

### DoubleLightPoleEnvironment

Two light poles for phototaxis tasks (use `LightTypeSensor`).

| Key | Default | Meaning |
|---|---|---|
| `width_pole`, `height_pole` | −1, 0 | Position of the first pole |
| `light_pole_distance` | 2.0 | Distance from the first pole to the second, along x |
| `light_pole_radius` | 0.1 | Pole radius |

### PhototaxisEnvironment

One light at a random place in every sample; every robot starts at a random place at
least `min_distance` from it, with a random heading. Use with `LightTypeSensor` and
`PhototaxisEvaluationFunction` (or `PhotophobiaEvaluationFunction`). `arena=1` adds walls.

| Key | Default | Meaning |
|---|---|---|
| `light_radius` | 0.1 | Light radius |
| `min_distance` | 1.5 | Smallest distance from a robot's start to the light |
| `margin` | 0.3 | Keeps the light and the robots this far from the edges |
| `lightposition`, `startposition` | random | Fixed places instead, such as `lightposition=(0,1.5)`. Use them with `walls`, which random places ignore. |
| `start_spread` | 0 | With `startposition`, robots start at random within this distance of it |
| `start_orientation` | random | Fixed heading at the start, in degrees |

### CollectiveTransportEnvironment

A heavy round object, a target zone and the robots, all at random places. The object is a prey, so
`PreySensor` senses it, and the target is a nest, so `NestSensor` does. The object only moves while
enough robots touch it. The statistic `delivered` is 1 once its centre has been inside the target.
`arena=1` adds walls. Use with `CollectiveTransportEvaluationFunction`.

| Key | Default | Meaning |
|---|---|---|
| `robots_needed` | 3 | Robots that must touch the object for it to move |
| `object_radius` | 0.2 | Radius of the object |
| `target_radius` | 0.4 | Radius of the target zone |
| `min_distance` | 1.2 | The object starts at least this far from the target, if there is room |
| `margin` | 0.3 | Keeps the target and the robots away from the edges. The object also gets room for a robot behind it. |

### PredatorPreyEnvironment

Some robots hunt the others. The first `predators` robots are the predators (team 1, red) and the
rest the prey (team 2, blue). These prey are robots, not the items that `PreySensor` senses: use
`TeamRobotSensor`. The statistic `caught` counts catches. Use with `HuntingEvaluationFunction` for
the predators and `EvasionEvaluationFunction` for the prey.

| Key | Default | Meaning |
|---|---|---|
| `predators` | 3 | Number of predators. All other robots are prey. |
| `catchers` | 1 | Predators that must be at a prey at once to catch it |
| `catch_distance` | 0.03 | How close to touching the prey they must be |
| `prey_behaviour` | flee | `flee`: the prey run from predators by a fixed rule, whatever the controller says (robots with a `TwoWheelActuator` only). `controller`: the controller drives them. |
| `flee_range` | 1.0 | With `flee`, how far away the prey notice a predator |
| `prey_speed` | 1.0 | Speed of the prey, relative to the predators |
| `respawn` | on | A caught prey reappears away from the predators. With 0 it is out for the rest of the sample. |
| `min_distance` | 1.0 | The prey start, and reappear, at least this far from every predator, if there is room |
| `margin` | 0.3 | Keeps the starting places away from the edges |

## 3D environments

3D environments have a floor (z = 0), a ceiling, a cylindrical boundary and optional
floating spherical obstacles. Use them with `MultirotorRobot` or `CrazyflieRobot`. See [3D worlds](../3d.md)
for a guide.

| Key | Default | Meaning |
|---|---|---|
| `ceiling` | 3.0 | Height of the ceiling |
| `num_obstacles` | 0 | Floating spherical obstacles, placed at random |
| `obstacle_radius` | 0.2 | Smallest obstacle radius |
| `obstacle_max_radius` | = obstacle_radius | Largest obstacle radius |
| `boundary` | depends | Radius of the cylinder robots cannot leave |

### AerialForageEnvironment

Prey float in the air around a nest sphere at the centre. Robots start inside the nest.
A prey released inside the nest is counted (`foraged`) and reappears elsewhere, never
inside an obstacle. Alias `Forage3DEnvironment`.

| Key | Default | Meaning |
|---|---|---|
| `nest_limit` | 0.5 | Nest sphere radius |
| `nest_height` | ceiling / 2 | Height of the nest centre |
| `forage_limit` | 2.5 | Prey appear within this horizontal distance of the centre |
| `num_prey` | 20 | Number of prey |
| `prey_min_height`, `prey_max_height` | 0.3, ceiling − 0.3 | Height range of the prey |
| `start_spread` | 0.8 × nest_limit | How far from the nest centre robots start |
| `boundary` | forage_limit + 0.5 | |

### Navigation3DEnvironment

Robots start at one end (x = −length/2) and must fly through a field of obstacles to a
target sphere at the other end, at a random height and sideways offset. The target is a
nest, so `NestSensor` senses it. The statistic `reached` counts robot-steps spent
inside it. Alias `ObstacleField3DEnvironment`.

| Key | Default | Meaning |
|---|---|---|
| `length` | 6 | Length of the course |
| `target_radius` | 0.4 | Target sphere radius |
| `lateral_range` | 1.0 | Largest sideways offset of the target |
| `num_obstacles` | 12 | |
| `obstacle_radius`, `obstacle_max_radius` | 0.25, 0.45 | |
| `boundary` | length / 2 + 1 | |
