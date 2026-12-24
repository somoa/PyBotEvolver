"""Drives a real e-puck2 from a computer, over a USB cable or Bluetooth.

It speaks the binary commands of the robot's factory program ("Asercom protocol v2"). Turn the
selector on the robot to 8 for USB or to 3 for Bluetooth, then switch the robot on.
"""
import argparse
import math
import struct
import time

from .runtime import Network, brightest, closeness, infrared_distance

# Change these if your robot behaves differently from the simulated one.
INFRARED_CURVE = (3731.0, 0.3, 0.7)          # see infrared_distance(); from the Enki simulator
STEPS_PER_METRE = 1000 / (math.pi * 0.041)   # 1000 motor steps turn a 41 mm wheel once
MAX_STEPS = 1100                             # the robot's program goes no faster, in steps per second
LIGHT_CONTRAST = 100                         # smaller differences between light sensors are ignored


class EPuck2:
    """The few commands a controller needs. ``port`` is an open pyserial port, or anything with
    ``read`` and ``write``."""

    def __init__(self, port):
        self.port = port

    def read(self):
        """The eight infrared readings, the eight ambient light readings and the distance in mm."""
        self.port.write(bytes((256 - ord("N"), 256 - ord("O"), 256 - 0x0D, 0)))
        data = self.port.read(34)
        if len(data) != 34:
            raise IOError("The robot does not answer. Is the selector at 8 (USB) or 3 (Bluetooth)?")
        v = struct.unpack("<17H", data)
        return v[:8], v[8:16], v[16]

    def set_speed(self, left, right):
        """Wheel speeds in motor steps per second."""
        self.port.write(struct.pack("<BhhB", 256 - ord("D"), left, right, 0))

    def set_colour(self, rgb):
        """The four coloured lights, 0 to 100 each."""
        self.port.write(bytes([256 - 0x0A] + list(rgb) * 4 + [0]))

    def calibrate(self):
        """Measure what the infrared sensors read with nothing around the robot."""
        self.port.write(b"K\r")
        time.sleep(4)
        self.port.reset_input_buffer()


def network_inputs(robot, infrared, ambient, distance):
    """e-puck2 readings -> network inputs, in the order the controller was trained with."""
    x = []
    for sensor in robot["sensors"]:
        if sensor["device"] == "infrared":
            x += [closeness(infrared_distance(p, INFRARED_CURVE) / 100, sensor["range"]) for p in infrared]
        elif sensor["device"] == "light":
            x += brightest(ambient, LIGHT_CONTRAST)
        elif sensor["device"] == "distance":  # 0 until the sensor has measured something
            x.append(closeness(distance / 1000, sensor["range"]) if distance else 0.0)
    return x


def commands(robot, y):
    """Network outputs -> wheel speeds in steps per second, and the colour or None."""
    speeds, colour, k = (0, 0), None, 0
    for actuator in robot["actuators"]:
        if actuator["device"] == "wheels":
            steps = [(v - 0.5) * 2 * actuator["speed"] * STEPS_PER_METRE for v in y[k:k + 2]]
            speeds = tuple(int(round(max(-MAX_STEPS, min(MAX_STEPS, s)))) for s in steps)
            k += 2
        elif actuator["device"] == "colour":
            colour = [0, 0, 0]
            for channel in actuator["channels"]:
                colour[channel] = int(round(100 * y[k]))
                k += 1
    return speeds, colour


def run(robot, epuck, seconds=0, only_sensors=False):
    network = Network(robot["network"])
    start = due = time.monotonic()
    try:
        while not seconds or time.monotonic() - start < seconds:
            readings = epuck.read()
            x = network_inputs(robot, *readings)
            if only_sensors:
                print("raw", *readings, " network inputs", ["%.2f" % v for v in x])
            else:
                speeds, colour = commands(robot, network.step(x))
                epuck.set_speed(*speeds)
                if colour is not None:
                    epuck.set_colour(colour)
            due = max(due + robot["dt"], time.monotonic())
            time.sleep(max(0.0, due - time.monotonic()))
    finally:
        epuck.set_speed(0, 0)


def main(robot, argv=None):
    p = argparse.ArgumentParser(description="Drive an e-puck2 with a controller trained in PyBotEvolver. "
                                            "Ctrl+C stops the robot.")
    p.add_argument("port", help="serial port of the robot: COM5, /dev/ttyACM2, /dev/cu.usbmodem..., /dev/rfcomm0")
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl+C)")
    p.add_argument("--sensors", action="store_true", help="only print the sensor readings; the robot does not move")
    p.add_argument("--calibrate", action="store_true",
                   help="first measure the infrared sensors with nothing around the robot (do this after switching it on)")
    a = p.parse_args(argv)
    import serial  # pip install pyserial
    with serial.Serial(a.port, 115200, timeout=1) as port:
        time.sleep(0.5)
        port.reset_input_buffer()  # the welcome message
        epuck = EPuck2(port)
        if a.calibrate:
            epuck.calibrate()
        print("Running. Press Ctrl+C to stop.")
        try:
            run(robot, epuck, a.seconds, a.sensors)
        except KeyboardInterrupt:
            pass
    print("Stopped.")
