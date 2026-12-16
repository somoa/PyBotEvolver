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
| `Navigation3DEvaluationFunction` | Navigation3D | Per step and robot: closeness to the target (1 at the target, 0 at the start distance), +1 inside the target, −`collisionpenalty` (default 1) while colliding. Averaged over robots and steps, so the best possible is about 2. |
| `EmptyEvaluationFunction` | any | Always 0. Useful for watching an environment. |

To write your own, see [Extending the simulator](../extending.md#a-new-fitness-function).
