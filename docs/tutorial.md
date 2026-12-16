# Tutorial: your first evolution

In this tutorial you evolve a robot that learns to circle a nest at a fixed distance.
Then you turn it into a swarm that forages for prey. It takes about 10 minutes.

## 1. Write the experiment file

Create a file called `circle.conf`:

```text
# A robot that should stay 0.5 m away from the nest
--output runs/circle

--robots
    classname=DifferentialDriveRobot,
    x=1, y=1,
    sensors=(
        NestSensor_1=(classname=NestSensor, range=2, numbersensors=4, id=1)
    ),
    actuators=(
        TwoWheelActuator_1=(classname=TwoWheelActuator, id=1)
    )

--controllers
    classname=NeuralNetworkController,
    network=(classname=CTRNNMultilayer, hiddennodes=5, inputs=auto, outputs=auto)

--environment classname=RoundForageEnvironment, numberofpreys=0, steps=500

--evaluation classname=StayAtDistanceToNestEvaluationFunction, distance=0.5

--population classname=MuLambdaPopulation, size=50, samples=3, generations=20

--random-seed 1
```

What each section says:

* `--robots`: one two-wheeled robot that starts at (1, 1). It has a nest sensor made of
  four cones (front, left, back, right), each seeing 2 m, and two motorised wheels.
* `--controllers`: a continuous-time recurrent neural network with 5 hidden neurons.
  `inputs=auto` connects every sensor to the network and `outputs=auto` connects the
  network to every actuator.
* `--environment`: a round arena with the nest at the centre and no prey. Each
  sample lasts 500 steps (50 seconds).
* `--evaluation`: the fitness rewards being 0.5 m from the nest at every step.
* `--population`: 50 genomes, each tested on 3 random samples, for 20 generations.

Check the file before running it:

```bash
pybotevolver info circle.conf
```

```text
Environment : RoundForageEnvironment (500 steps)
Robots      : DifferentialDriveRobot x 1
  sensor    : NestSensor id=1 values=4
  actuator  : TwoWheelActuator id=1
Controller  : NeuralNetworkController
  network   : CTRNNMultilayer inputs=4 outputs=2
Genome      : 67 genes
```

## 2. Evolve

```bash
pybotevolver evolve circle.conf
```

Every generation prints the best, average and worst fitness:

```text
Generation 0    Highest: 149.6394   Average: 58.0540    Lowest: 18.5910   (0.36s)
Generation 1    Highest: 206.6203   Average: 99.9291    Lowest: 31.2118   (0.20s)
Generation 2    Highest: 218.3951   Average: 118.5063   Lowest: 28.0559   (0.21s)
...
Done in 5.5s. Best fitness 231.2093
```

The fitness adds up to 1 point per step spent exactly 0.5 m from the nest, so 500 is
the ceiling. The numbers depend on `--random-seed` and on how many CPU cores you have.
The best fitness should climb over the generations. The first generation can take
longer while the simulator compiles.
Press Ctrl+C at any time; everything up to the last finished generation is saved in
`runs/circle`.

## 3. Watch the result

```bash
pybotevolver view runs/circle
```

A window opens and replays the best controller of the last generation. The grey disc is
the nest and the black line shows where each robot is heading. To save a GIF instead:

```bash
pybotevolver view runs/circle --save circle.gif --speed 4
```

`--speed 4` draws one frame every four simulation steps, which makes the file smaller.

## 4. Measure it properly

Evolution saw each genome on only 3 samples. To see how well the best controller does
on 100 starting positions it has never seen:

```bash
pybotevolver posteval runs/circle --samples 100
```

```text
Post-evaluation over 100 samples: mean 225.5830  std 10.7088  min 192.3131  max 242.9142
```

## 5. Keep going

The run stopped after 20 generations. To continue it up to generation 60:

```bash
pybotevolver evolve runs/circle/_restartevolution.conf --set "--population +generations=60"
```

`--set` appends extra lines to the experiment file. The `+` merges the new values into
the existing `--population` section instead of replacing it.

## 6. From one robot to a foraging swarm

Open `examples/forage.conf`. Compared with `circle.conf` it changes three things:

* `numberofrobots=5`, plus more sensors: whether the robot carries a prey
  (`PreyCarriedSensor`), where the prey are (`PreySensor`) and where the other robots are
  (`RobotSensor`).
* A `PreyPickerActuator` that lets the network pick up and drop prey.
* `numberofpreys=20` and `ForagingEvaluationFunction`, which counts the prey brought
  back to the nest.

```bash
pybotevolver evolve examples/forage.conf --set "--population +generations=30"
pybotevolver view runs/forage
```

Robots turn red while they carry a prey.

## Where to go next

* [Experiment files](experiment-files.md) explains the syntax in full.
* The [reference pages](reference/sensors.md) list every sensor, actuator, environment
  and fitness function with their parameters.
* [3D worlds](3d.md) shows how to evolve flying robots.
