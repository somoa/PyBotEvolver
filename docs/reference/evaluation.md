# Evaluation functions

The `--evaluation` section is the fitness function: the number evolution tries to
maximise. It is computed for each sample, and a genome's fitness is the average over its
samples.

```text
--evaluation classname=ForagingEvaluationFunction
```

| Function | Use with | Fitness |
|---|---|---|
| `ForagingEvaluationFunction` | RoundForage, GroupedPrey, AerialForage | Number of prey delivered to the nest |
| `SimpleForagingEvaluationFunction` | RoundForage, GroupedPrey | Prey delivered, plus small rewards that help early generations: carrying a prey, prey being close to the nest, and penalties for leaving the forage area (`foragelimit`) or going past `forbiddenarea` |
| `StayAtDistanceToNestEvaluationFunction` | any 2D environment with a nest at the centre | Sum over steps and robots of 0.1 / (\|distance − target\| + 0.1). `distance` (default 1.0) is the target distance from the centre. |
| `PreyAggregationEvaluationFunction` | EmptyEnvironment, RoundForage | Rewards robots for being close to each other (and to prey), averaged over steps. Robots that are colliding do not count. Keys: `robotdistance`, `robotpercentage`, `preydistance`, `preypercentage` (all default 1). |
| `TwoNestForagingEvaluationFunction` | TwoNestForage | Food delivered to nest `a`, `b` or `both` (key `nest`, default both) |
| `Navigation3DEvaluationFunction` | Navigation3D | Per step and robot: closeness to the target (1 at the target, 0 at the start distance), +1 inside the target, −`collisionpenalty` (default 1) while colliding. Averaged over robots and steps, so the best possible is about 2. Scores every robot separately for [reinforcement learning](../rl.md). |
| `PhototaxisEvaluationFunction` | Phototaxis | Per step and robot: how much of its starting distance to the light the robot has covered (0 at the start, 1 on the light), minus `wallpenalty` (default 0.5) while colliding, divided by the number of steps. Averaged over the robots. Scores every robot separately (see below). |
| `PhotophobiaEvaluationFunction` | Phototaxis | The opposite: per step and robot, the distance to the light divided by `distance` (default the arena diagonal), up to 1, minus the same wall penalty |
| `AggregationEvaluationFunction` | Scattered, or any 2D environment | Per step and robot: closeness to every other robot, averaged (1 when touching, 0 at `distance`, default 2 m), divided by the number of steps. Between 0 and 1. Scores every robot separately. |
| `CoverageEvaluationFunction` | Scattered, or any 2D environment | Floor within `radius` (default 0.6 m) of a robot, divided by the most the swarm could cover, averaged over the steps. `cell` (default 0.2 m) is the size of the squares it counts. Scores every robot separately: a spot counts for the closest robot. |
| `ExplorationEvaluationFunction` | Scattered, or any 2D environment | The share of the arena's squares that robots have visited, minus `wallpenalty` (default 0.5) times the share of the time spent touching something. `cell` (default 0.2 m) is the size of a square. |
| `GuidedForagingEvaluationFunction` | RoundForage, AerialForage | Meant as a [reinforcement learning](../rl.md) reward. Each robot scores `delivery` (default 1) per prey it brings home, and holds `pickup` (0.2) plus up to `carry` (0.5) while carrying one towards the nest. |
| `EmptyEvaluationFunction` | any | Always 0. Useful for watching an environment. |

Some functions also score each robot separately (`get_robot_fitness()`). Evolution only
uses the total, but [reinforcement learning](../rl.md) can then give every robot its own reward.

To write your own, see [Extending the simulator](../extending.md#a-new-fitness-function).
