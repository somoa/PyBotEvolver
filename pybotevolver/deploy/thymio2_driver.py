"""Drives a real Thymio II from a computer: through Thymio Suite and the tdmclient package, or directly
over a USB cable with ``--usb``, for a small computer that rides on the robot, such as a Raspberry Pi."""
import argparse
import signal
import struct
import time

from .runtime import Network, closeness, infrared_distance

# Change these if your robot behaves differently from the simulated one.
INFRARED_CURVE = (4505.0, 0.03, 73.0)   # see infrared_distance(); from the Enki simulator
UNITS_PER_METRE = 500 / 0.166           # wheel speed: 500 units are about 16.6 cm/s
MAX_UNITS = 500
DARK_FLOOR = 400                        # prox.ground.delta below this counts as "in the nest"


def network_inputs(robot, prox, ground):
    """Thymio readings -> network inputs, in the order the controller was trained with."""
    x = []
    for sensor in robot["sensors"]:
        if sensor["device"] == "infrared":
            x += [closeness(infrared_distance(p, INFRARED_CURVE) / 100, sensor["range"]) for p in prox]
        elif sensor["device"] == "ground":
            x += [1.0 if g < DARK_FLOOR else 0.0 for g in ground]
    return x


def commands(robot, y):
    """Network outputs -> Thymio variables."""
    out, k = {}, 0
    for actuator in robot["actuators"]:
        if actuator["device"] == "wheels":
            for side in ("left", "right"):
                units = (y[k] - 0.5) * 2 * actuator["speed"] * UNITS_PER_METRE
                out["motor.%s.target" % side] = [int(round(max(-MAX_UNITS, min(MAX_UNITS, units))))]
                k += 1
        elif actuator["device"] == "colour":
            top = [0, 0, 0]
            for channel in actuator["channels"]:
                top[channel] = int(round(32 * y[k]))
                k += 1
            out["leds.top"] = top
    return out


class ThymioUSB:
    """A Thymio at the other end of a USB cable, without Thymio Suite. It speaks the few messages of the
    robot's Aseba protocol that a controller needs. ``port`` is an open pyserial port, or anything with
    ``read`` and ``write``."""

    DESCRIPTION, VARIABLE, VARIABLES, PRESENT = 0x9000, 0x9001, 0x9005, 0x900C           # from the robot
    GET_VARIABLES, SET_VARIABLES, GET_DESCRIPTION, LIST_NODES = 0xA00B, 0xA00C, 0xA010, 0xA011   # to the robot
    PROTOCOL = 5

    def __init__(self, port, timeout=5):
        self.port = port
        self.places = {}  # name of a variable -> where it is in the robot's memory, and its length
        self.send(self.LIST_NODES, self.PROTOCOL)
        self.node, _ = self.wait(self.PRESENT, timeout)
        self.send(self.GET_DESCRIPTION, self.node, self.PROTOCOL)
        _, data = self.wait(self.DESCRIPTION, timeout)
        # the name of the robot, then seven numbers of which the fifth counts the variables
        place, count = 0, struct.unpack_from("<5H", data, 1 + data[0])[4]
        for _ in range(count):
            _, data = self.wait(self.VARIABLE, timeout)
            length = struct.unpack_from("<H", data)[0]
            self.places[data[3:3 + data[2]].decode()] = place, length
            place += length

    def send(self, message, *numbers):
        """Every message is its length, its sender (a computer is 1), its type and 16-bit numbers."""
        self.port.write(struct.pack("<3H%dH" % len(numbers), 2 * len(numbers), 1, message,
                                    *(n & 0xFFFF for n in numbers)))

    def receive(self, count):
        data = self.port.read(count)
        if len(data) != count:
            raise IOError("The Thymio does not answer. Is it switched on, and is Thymio Suite closed?")
        return data

    def wait(self, message, timeout=1):
        """The sender and the content of the next message of this type. Others are skipped."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            length, node, kind = struct.unpack("<3H", self.receive(6))
            data = self.receive(length)
            if kind == message:
                return node, data
        raise IOError("The Thymio does not answer as expected. Update it with Thymio Suite and try again")

    def __getitem__(self, name):
        """Ask the robot for a variable, as a list of numbers."""
        place, length = self.places[name]
        self.send(self.GET_VARIABLES, self.node, place, length)
        while True:
            _, data = self.wait(self.VARIABLES)
            values = struct.unpack("<%dh" % (len(data) // 2), data)
            if values[0] == place and len(values) == length + 1:
                return list(values[1:])

    def __setitem__(self, name, values):
        self.send(self.SET_VARIABLES, self.node, self.places[name][0], *values)


def find_port():
    """The USB port of the Thymio."""
    from serial.tools import list_ports
    ports = [p for p in list_ports.comports() if p.vid is not None]
    ports = [p for p in ports if "thymio" in str(p.description).lower()] or ports
    if len(ports) != 1:
        raise SystemExit("No Thymio found on USB." if not ports else "Which one is the Thymio? Give its port after "
                         "--usb: %s" % ", ".join(p.device for p in ports))
    return ports[0].device


def show(x, prox, ground):
    print("raw", prox, ground, " network inputs", ["%.2f" % v for v in x])


def run_usb(robot, thymio, seconds=0, only_sensors=False, button=False, stopping=()):
    """Runs the controller until ``stopping`` is no longer empty, or for some seconds. Returns how many
    steps it made, and how many of them took longer than a step may take."""
    network = Network(robot["network"])
    while button and not stopping and not thymio["button.center"][0]:
        time.sleep(0.05)
    steps = late = 0
    start = due = time.monotonic()
    try:
        while not stopping and (not seconds or time.monotonic() - start < seconds):
            prox, ground = thymio["prox.horizontal"], thymio["prox.ground.delta"]
            x = network_inputs(robot, prox, ground)
            if only_sensors:
                show(x, prox, ground)
            else:
                for name, values in commands(robot, network.step(x)).items():
                    thymio[name] = values
            steps, now = steps + 1, time.monotonic()
            late += now > due + robot["dt"]
            due = max(due + robot["dt"], now)
            time.sleep(max(0.0, due - time.monotonic()))
    finally:
        thymio["motor.left.target"] = [0]
        thymio["motor.right.target"] = [0]
    return steps, late


def main(robot, argv=None):
    p = argparse.ArgumentParser(description="Drive a Thymio II with a controller trained in PyBotEvolver. "
                                            "Start Thymio Suite first, or connect directly with --usb. "
                                            "Ctrl+C stops the robot.")
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl+C)")
    p.add_argument("--sensors", action="store_true", help="only print the sensor readings; the robot does not move")
    p.add_argument("--usb", nargs="?", const="", metavar="PORT",
                   help="connect directly over USB, without Thymio Suite. PORT is only needed when other devices are "
                        "connected too: /dev/ttyACM0, COM5, /dev/cu.usbmodem...")
    p.add_argument("--button", action="store_true", help="with --usb: wait for the robot's centre button, then start")
    a = p.parse_args(argv)
    if a.button and a.usb is None:
        p.error("--button needs --usb")
    stopping = []
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):  # Ctrl+C, kill, lost connection: stop the motors before leaving
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: stopping.append(True))
    if a.usb is not None:
        import serial  # pip install pyserial
        with serial.Serial(a.usb or find_port(), 115200, timeout=1, write_timeout=1) as port:
            port.reset_input_buffer()
            thymio = ThymioUSB(port)
            print("Press the centre button to start." if a.button else "Running. Press Ctrl+C to stop.", flush=True)
            steps, late = run_usb(robot, thymio, a.seconds, a.sensors, a.button, stopping)
        print("%d steps, %d of them late.%s" % (steps, late, " This computer or the cable is too slow for the controller."
                                                if late > steps / 20 else ""))
        print("Stopped.")
        return
    from tdmclient import ClientAsync  # pip install tdmclient
    network = Network(robot["network"])

    with ClientAsync() as client:
        async def run():
            with await client.lock() as node:
                await node.wait_for_variables({"prox.horizontal", "prox.ground.delta"})
                print("Running. Press Ctrl+C to stop.")
                start = due = time.monotonic()
                try:
                    while not stopping and (not a.seconds or time.monotonic() - start < a.seconds):
                        prox, ground = list(node["prox.horizontal"]), list(node["prox.ground.delta"])
                        x = network_inputs(robot, prox, ground)
                        if a.sensors:
                            show(x, prox, ground)
                        else:
                            node.send_set_variables(commands(robot, network.step(x)))
                        due = max(due + robot["dt"], time.monotonic())
                        await client.sleep(max(0.001, due - time.monotonic()))
                finally:
                    await node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})
        client.run_async_program(run)
    print("Stopped.")
