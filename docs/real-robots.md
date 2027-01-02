# Real robots

A controller trained for a [Thymio II](reference/robots.md#thymio2robot) or an
[e-puck2](reference/robots.md#epuck2robot) can be turned into a program for the real robot:

```bash
pybotevolver evolve examples/thymio_explore.conf      # train with small flaws, see below
pybotevolver export runs/thymio_explore               # writes thymio2_controller.aesl
```

!!! warning "Not yet tried on a physical robot"
    The exported programs were checked with the robots' own compilers and with simulated robots
    ([what was tested](#what-was-tested)), but never on real hardware. For the first run, hold the
    robot in your hand or put it on blocks, then use the floor, not a table.

## Train for the real world

No two real robots are alike, and none is exactly like its model. A controller trained in a perfect
simulator can come to rely on details that the real world does not have. The `--variation` section
gives every robot in every trial its own small flaws, so that only controllers that cope with
all of them score well (this is called domain randomisation):

```text
--variation level=1
```

| Key | At `level=1` | Meaning |
|---|---|---|
| `level` | 1 | Scales all the settings below. 0 is a perfect robot, 2 doubles every flaw. |
| `sensor_gain` | 0.2 | Each sensor value is multiplied by its own factor, between 0.8 and 1.2 |
| `sensor_offset` | 0.03 | A constant between −0.03 and 0.03 is added to each sensor value |
| `sensor_noise` | 0.03 | Random noise added to each value at every step (standard deviation) |
| `sensor_failure` | 0 | Chance that a sensor value is dead for the whole trial and always 0. Not scaled by `level`. |
| `motor_gain` | 0.1 | Each wheel turns up to 10% faster or slower than asked |
| `wheelbase` | 0.05 | The distance between the wheels is up to 5% wrong, so turns are too fast or too slow |
| `delay` | 1 | The robot reacts to sensor values that are up to this many steps old |

A key that you give yourself replaces the value that `level` would set. For example,
`--variation level=1, delay=0` has all the flaws except the late reaction.

The flaws work with every robot, sensor and task, for evolution and for
[reinforcement learning](rl.md). `motor_gain` and `wheelbase` need a robot with wheels. Sensors that
only say yes or no, such as `InNestSensor` and `ThymioGroundSensor`, have no gain, offset or noise.
All genomes of a generation face the same flaws, so the comparison stays fair.

To see how sensitive a trained controller is, test it with other flaws:

```bash
pybotevolver posteval runs/thymio_explore --set "--variation level=0"
pybotevolver posteval runs/thymio_explore --set "--variation level=2"
```

### Does it help?

In simulation, a little to clearly, depending on the task. Average fitness over 200 trials for the two
example experiments, trained with and without variation:

| Tested on | Thymio, trained without | Thymio, trained with | e-puck2, trained without | e-puck2, trained with |
|---|---|---|---|---|
| Perfect robots | **0.715** | 0.670 | 0.890 | 0.892 |
| `level=1` flaws | 0.607 | **0.632** | 0.845 | **0.883** |
| `level=2` flaws | 0.546 | **0.569** | 0.727 | **0.853** |

The Thymio columns average three evolutions each, the e-puck2 columns are one evolution each. These numbers say
nothing yet about real robots.

## Which experiments can be exported

Train with things the real robot has:

| Robot | Sensors | Actuators |
|---|---|---|
| `Thymio2Robot` | `ThymioProximitySensor`, `ThymioGroundSensor` | `TwoWheelActuator`, `RobotRGBColorActuator` (top light) |
| `EPuck2Robot` | `EPuckProximitySensor`, `EPuckDistanceSensor`, [`EPuckLightSensor`](reference/sensors.md#epucklightsensor) | `TwoWheelActuator`, `RobotRGBColorActuator` (the four RGB lights) |

`export` refuses anything else and says what to use instead. Evolved networks (`CTRNNMultilayer`,
`MultilayerPerceptron`, `Perceptron`) work, and so do policies trained with [`train-rl`](rl.md) by PPO
or A2C, or by the built-in multi-group trainer. Before writing the program, `export` compares the
network with the simulator's own on 50 random inputs.

Make the real arena like the simulated one: same size, light-coloured walls, and a dark
floor patch where the simulation has a nest (Thymio). For the e-puck2, set `max_speed=0.14` in
`TwoWheelActuator`, because its own program does not go faster than 0.142 m/s.

## The export command

```bash
pybotevolver export runs/thymio_explore
pybotevolver export runs/epuck2_light --format c --output my_robot
```

| Option | Default | Meaning |
|---|---|---|
| `--format` | see below | `aseba`, `python` or `c` |
| `--output` | `thymio2_controller.aesl`, `epuck2_controller.py`... | The file to write, or the folder for `--format c` |
| `--generation N` | last | Export the best controller of generation N |
| `--group NAME` | | Which controller, when groups of robots have [different ones](reference/controllers.md#policycontroller-different-controllers-for-different-robots) |

| Robot | Format | Where the network runs |
|---|---|---|
| Thymio II | `aseba` (default) | On the robot |
| Thymio II | `python` | On your computer, which reads the sensors and drives the wheels all the time |
| e-puck2 | `python` (default) | On your computer, by USB cable or Bluetooth |
| e-puck2 | `c` | On the robot |

## Thymio II

### On the robot

1. Install [Thymio Suite](https://www.thymio.org) and connect the robot.
2. Open the `.aesl` file in Aseba Studio, load it and run it.
3. Press the **centre button** to start, and again to stop. The top light is green when it starts and red
   when it stops, unless the controller uses that light itself.

The Thymio has little memory and only 16-bit whole numbers. Networks of about 10 hidden CTRNN neurons or 20
perceptron neurons fit. When a network is too large, or loses too much precision, `export` says so and
writes the Python program instead.

### From a computer

```bash
pybotevolver export runs/thymio_explore --format python
pip install tdmclient
python thymio2_controller.py --sensors     # only shows the sensor values, does not move
python thymio2_controller.py               # Ctrl+C stops the robot
```

Thymio Suite must be open, with the robot connected. The program needs nothing from PyBotEvolver, so you can
copy it to another computer.

With `--usb` the program talks to the robot directly over the USB cable. Close Thymio Suite first, because only one
program can use the cable at a time:

```bash
pip install pyserial
python thymio2_controller.py --usb --sensors
python thymio2_controller.py --usb --seconds 60
```

| Option | Meaning |
|---|---|
| `--usb [PORT]` | Connect directly. The port is only needed when other USB devices are connected too, for example `--usb /dev/ttyACM0` |
| `--button` | With `--usb`: wait for the centre button before starting |
| `--seconds S` | Stop after this long |
| `--sensors` | Only show the sensor values. The robot does not move. |

### With a Raspberry Pi on the robot

A small computer on its back makes any Thymio II wireless. It runs policies from deep RL and networks that are too
large for the robot itself, and several robots can work as a swarm.

You need a Raspberry Pi with Wi-Fi, a power bank, and a cable from the Pi's USB data port to the Thymio. These small
models fit:

| Model | Wi-Fi | System to install with Raspberry Pi Imager |
|---|---|---|
| Zero 2 W | Yes | Raspberry Pi OS Lite, 64-bit or 32-bit |
| Zero W | Yes | Raspberry Pi OS Lite (Legacy, 32-bit). The 64-bit one does not start. |
| Zero, without the W | No | Not suitable: a Wi-Fi stick would need its only data port |

On all of them the data port is the micro-USB port marked *USB*, not *PWR*, and the cable must be an OTG cable. In
Raspberry Pi Imager, set the robot's name (here `thymio1`), a user (here `pi`), the Wi-Fi and SSH. Then:

```bash
ssh pi@thymio1.local "sudo apt install -y python3-serial"        # once
scp thymio2_controller.py pi@thymio1.local:
ssh pi@thymio1.local "python3 thymio2_controller.py --usb --seconds 60"
```

To start several robots together from a Mac or Linux computer:

```bash
for i in 1 2 3 4 5 6; do
    ssh pi@thymio$i.local "python3 thymio2_controller.py --usb --seconds 60" &
done
wait
```

!!! warning "Always give `--seconds`"
    The Pi keeps driving the robot when the Wi-Fi connection is lost, and if the Pi itself loses power, the Thymio may keep
    the last speed it was given. Stay close enough to pick it up.

At the end the program says how many steps were late. The Zero W is much slower than the Zero 2 W, but a policy with two
layers of 64 neurons should still leave it time to spare. If more than a few steps are late, use a smaller network.

The extra weight can make the robot slower, and the cable can hide the rear sensors. Check both with the Pi mounted
([how](#if-the-robot-behaves-differently)).

## e-puck2

### From a computer

The robot needs GCtronic's standard program, with which it is sold.

1. Set the selector to **8** for the USB cable or to **3** for Bluetooth, and switch the robot on.
2. Find its serial port: `COM5` on Windows, `/dev/cu.usbmodem...` on a Mac, `/dev/ttyACM...` on Linux.
   The USB cable shows more than one port. If one does not answer, try the other.
3. Run:

```bash
pip install pyserial
python epuck2_controller.py /dev/ttyACM2 --calibrate --sensors   # shows the sensor values
python epuck2_controller.py /dev/ttyACM2 --calibrate             # Ctrl+C stops the robot
```

`--calibrate` measures what the infrared sensors read with nothing around, so keep 10 cm free on every side
while it starts.

### On the robot

`--format c` writes a folder with the network (`controller.c`), the robot's program (`main.c`) and a
`Makefile`. It needs GCtronic's
[library](https://github.com/e-puck2/e-puck2_main-processor) and the ARM compiler:

```bash
git clone --recursive https://github.com/e-puck2/e-puck2_main-processor
cd epuck2_controller
make GLOBAL_PATH=/full/path/to/e-puck2_main-processor
```

Load the `.elf` file from the `build` folder as GCtronic explains in the
[e-puck2 manual](https://www.gctronic.com/doc/index.php/e-puck2). It replaces the robot's standard program, so
load that one again to go back. Turn the selector away from 0 to start, and back to 0 to stop.

`controller.c` is plain C99 without any robot code, so it can also be used on other machines.

## If the robot behaves differently

Compare the sensors first. Run the Python program with `--sensors` and hold a white wall 3 cm away: a Thymio
sensor should show about 0.79 and an e-puck2 sensor about 0.5. The numbers to adjust are at the top of the
Python program and in `main.c`:

| Setting | Meaning |
|---|---|
| `INFRARED_CURVE` (`M`, `X0`, `C` in C) | How a raw infrared reading becomes a distance. The values come from the [Enki](https://github.com/enki-community/enki) simulator. Dark walls reflect less and look further away. |
| `UNITS_PER_METRE` (Thymio) | Wheel speed. 500 units are about 16.6 cm/s here, and robots differ. |
| `DARK_FLOOR` (Thymio) | Ground readings below this count as the nest |
| `LIGHT_CONTRAST` (e-puck2) | Smaller differences between the light sensors are ignored, so the robot reads 0 in even light |

In the Aseba program these numbers are already worked into tables. To change them, edit
`pybotevolver/deploy/thymio2_driver.py` and export again.

If the sensors are right and the behaviour is not, train again with a higher `--variation level`.

## What was tested

| | Checked | Not checked |
|---|---|---|
| Thymio, `aseba` | Compiled with the real Aseba compiler and run in the real Aseba virtual machine with the Thymio's memory limits. Wheel commands stayed within 9 units (of 500) of the exact network. Six controllers also drove a Thymio in Enki, a different simulator, for 60 runs of one minute each: they explored, and got stuck in 3 of 360 runs. | A physical Thymio. The time one step takes on its processor. |
| Thymio, `python` | Driven through tdmclient's dummy robot, including the stop on Ctrl+C | A physical Thymio |
| Thymio, `python --usb` | Driven against an imitation of the robot's side of the USB cable, written from the Aseba protocol, including the stop on Ctrl+C | A physical Thymio, a Raspberry Pi |
| e-puck2, `python` | Driven against an imitation of the robot's serial protocol, written from its source code | A physical e-puck2, USB and Bluetooth |
| e-puck2, `c` | Compiled and linked with GCtronic's library. The network gives the same numbers as the simulator. | The program was never run |

If you try one, please report what happened in an
[issue](https://github.com/somoa/PyBotEvolver/issues).
