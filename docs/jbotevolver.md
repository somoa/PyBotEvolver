# Coming from JBotEvolver

PyBotEvolver reads JBotEvolver experiment files and keeps its component names, genome
layouts and output folder layout. Most experiments run unchanged.

## Running an existing experiment

```bash
pybotevolver evolve path/to/experiment.conf
pybotevolver info path/to/experiment.conf      # check what was recognised
```

What is understood as is:

* the `--section key=value` syntax, `+` merges, nested parentheses and trailing commas,
* the setting names of JBotEvolver, in any mixture of upper and lower case: `numberOfRobots` is read as `num_robots`
  and `samples` as `episodes` ([list](migration.md#settings)),
* full Java class names (`simulation.robot.sensors.SimpleNestSensor`),
* the `Simple...Sensor` names (mapped to the current sensor),
* unknown `...NNInput` classes (they become `SensorNNInput`, which reads all of a sensor's values),
* the misspelt `MulitlayerPerceptron`,
* `ConillonTaskExecutor`, which runs locally on all cores.

## Reusing controllers evolved in Java

Genome layouts are identical, so the weights of a Java-evolved controller can be used
directly. Put them in the experiment with `weights=(...)` in `--controllers`, then view
or post-evaluate.

JBotEvolver computed distances and sigmoids with fast approximations (jafama's
`sqrtQuick` and `expQuick`), and controllers evolved there learned to rely on them. Add

```text
--simulator java_math=1
```

to reproduce them exactly. With it, sensor readings and network outputs match the Java
simulator bit for bit. Measured on controllers evolved by JBotEvolver:

| Controller | Java, 100 samples | PyBotEvolver, `java_math=1` |
|---|---|---|
| gotoNest | 712.9 | 708.2 |
| forage | 3.24 | 3.38 |

`java_math=1` runs at about half speed, so use it only for Java-evolved controllers.
New evolutions do not need it.

## Differences

| Topic | JBotEvolver | PyBotEvolver |
|---|---|---|
| Saved populations | Java serialised objects | `populations/populationN.npz` (NumPy) |
| Parallel evaluation | Threads, or the Conillon cluster | Processes on one machine |
| Robot–robot collisions | Resolved one pair after another | Resolved for all pairs at once. For sparse contacts the outcome is the same. |
| `cosQuick` | Approximate cosine | Exact cosine |
| CTRNN outputs | Accumulate across steps (a quirk) | Same by default, `resetoutputs=1` turns it off |
| Viewer | Swing GUI | Matplotlib replay, with GIF or MP4 export |
| 3D | Not available | Flying robots and 3D tasks |

## Not available

* Aquatic drones, Raspberry Pi and Thymio hardware controllers, and the drone control console
  (a simulated Thymio II is available as [`Thymio2Robot`](reference/robots.md#thymio2robot))
* The Swing GUIs and the configuration editor
* Distributed evaluation over a cluster (Conillon)
* Co-evolution
* Blender export

## Converting a `.conf` file to YAML

```bash
pybotevolver convert experiment.conf experiment.yaml
```

The extension picks the format: `.yaml`, `.json` or `.conf`.
