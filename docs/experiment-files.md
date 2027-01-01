# Experiment files

An experiment file describes everything about a run. PyBotEvolver reads two formats that
mean exactly the same thing: the JBotEvolver `.conf` format and YAML (or JSON).

## Sections

| Section | Required | What it describes | Reference |
|---|---|---|---|
| `--robots` | yes | Robot type, how many, their sensors and actuators | [Robots](reference/robots.md), [Sensors](reference/sensors.md), [Actuators](reference/actuators.md) |
| `--controllers` | no | The controller, usually a neural network (default: a CTRNN wired to everything) | [Controllers](reference/controllers.md) |
| `--environment` | yes | The world, the task's objects and the length of a sample | [Environments](reference/environments.md) |
| `--evaluation` | for evolution | The fitness function | [Evaluation](reference/evaluation.md) |
| `--population` | no | Evolutionary algorithm, population size, samples, generations | [Evolution](reference/evolution.md) |
| `--evolution` | no | The evolution driver (`GenerationalEvolution`) | [Evolution](reference/evolution.md) |
| `--executor` | no | Run evaluations on one core or all cores | [Evolution](reference/evolution.md) |
| `--simulator` | no | `time_delta` (seconds per step, default 0.1) and `java_math` | below |
| `--variation` | no | Small random flaws in every robot, to prepare controllers for the real world | [Real robots](real-robots.md#train-for-the-real-world) |
| `--failures` | no | Robots that stop, or lose their sensors, during the trial | [Robot failures](failures.md) |
| `--output` | no | Folder where results are saved | [Running experiments](running.md) |
| `--random-seed` | no | Master seed (default 1). Same seed and same file give the same run. | |

## The `.conf` format

```text
# Comments start with #
--section key=value, key=value, nested=(key=value, key=(...))
```

Rules:

* A line starting with `--name` opens a section. Its value continues over the following
  lines until the next `--name`, so long sections can be split over many lines.
* Inside a section, entries are `key=value` separated by commas. Spaces and line breaks
  are ignored, so file names in them cannot have spaces. The folder given to `--output` can.
* Parentheses nest: `sensors=(NestSensor_1=(classname=NestSensor, range=2, id=1))`.
  A list of numbers is also written in parentheses: `elevations=(-50,0,50)`.
* Keys are not case sensitive. The names of JBotEvolver and of version 0.1 still work: `numberOfRobots` is
  `num_robots`, and `samples` is `episodes`. [Moving from 0.1 to 0.2](migration.md#settings) lists them.
* A key without a value is a flag that is on: `arena` is the same as `arena=1`.
  Booleans accept `1/0` and `true/false`.
* `classname` picks the component. Short names (`NestSensor`) and full Java names
  (`simulation.robot.sensors.NestSensor`) both work.
* If a key appears twice in one section, the first one wins.

### Overriding and merging sections

If a section appears twice, the later one replaces the earlier one. Starting the value
with `+` merges instead: the new keys are added and win over the old ones.

```text
--population classname=MuLambdaPopulation, size=100, generations=100
--population +generations=500        # keeps size=100, changes generations
```

This is what `--set` does on the command line:

```bash
pybotevolver evolve forage.conf --set "--population +generations=500" --set "--environment +steps=2000"
```

### Naming sensors and actuators

Inside `sensors=(...)` and `actuators=(...)` each entry needs a unique name. By
convention it is the class name plus the id (`NestSensor_2`), but any name works. If the
entry has no `classname`, the name itself is used as the class name. The `id` is
how explicit network inputs and outputs refer to a component (see
[Controllers](reference/controllers.md)).

## The YAML format

Every `--section` becomes a top-level key (without the dashes) and every nested
parenthesis becomes a nested mapping. This is `examples/go_to_nest.yaml`:

```yaml
output: runs/go_to_nest
random-seed: 1

robots:
  classname: DifferentialDriveRobot
  x: 1
  y: 1
  sensors:
    NestSensor_1: {classname: NestSensor, range: 2, num_sensors: 4, id: 1}
  actuators:
    TwoWheelActuator_1: {classname: TwoWheelActuator, id: 1}

controllers:
  classname: NeuralNetworkController
  network: {classname: CTRNNMultilayer, inputs: auto, outputs: auto}

environment: {classname: RoundForageEnvironment, num_prey: 0, steps: 1000}
evaluation: {classname: StayAtDistanceToNestEvaluationFunction, distance: 0.5}
population: {classname: MuLambdaPopulation, size: 100, episodes: 5, generations: 50}
executor: {classname: ParallelTaskExecutor}
```

Lists are written as YAML lists: `elevations: [-50, 0, 50]`. A flag is `arena: 1`.
JSON files use the same structure. `--set` works with YAML files too.

## The `--simulator` section

| Key | Default | Meaning |
|---|---|---|
| `time_delta` | 0.1 | Seconds per simulation step |
| `java_math` | 0 | Reproduce JBotEvolver's approximate square root and exponential exactly. Use it to replay controllers evolved in Java. About half the speed. See [Coming from JBotEvolver](jbotevolver.md). |

## A complete annotated example

```text
--output runs/forage                         # results folder

--robots
    classname=DifferentialDriveRobot,
    num_robots=5,                        # 5 robots per world
    sensors=(
        PreyCarriedSensor_1=(classname=PreyCarriedSensor, id=1),
        NestSensor_2=(classname=NestSensor, range=3, num_sensors=4, id=2),
        PreySensor_3=(classname=PreySensor, range=1, num_sensors=4, id=3),
        RobotSensor_4=(classname=RobotSensor, range=0.5, num_sensors=4, id=4)
    ),
    actuators=(
        TwoWheelActuator_1=(classname=TwoWheelActuator, id=1),
        PreyPickerActuator_2=(classname=PreyPickerActuator, id=2)
    )

--controllers
    classname=NeuralNetworkController,
    network=(classname=CTRNNMultilayer, hidden_nodes=5, inputs=auto, outputs=auto)

--environment
    classname=RoundForageEnvironment,
    num_prey=20, nest_limit=0.5, forage_limit=2,
    steps=1000                               # 100 s per sample

--evaluation classname=ForagingEvaluationFunction

--population
    classname=MuLambdaPopulation,
    size=100, episodes=5, generations=100, mutation_rate=0.1

--executor classname=ParallelTaskExecutor     # use all CPU cores
--random-seed 1
```
