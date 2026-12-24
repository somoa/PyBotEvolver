"""Drives a real Thymio II from a computer, through Thymio Suite and the tdmclient package."""
import argparse
import signal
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


def main(robot, argv=None):
    p = argparse.ArgumentParser(description="Drive a Thymio II with a controller trained in PyBotEvolver. "
                                            "Start Thymio Suite first. Ctrl+C stops the robot.")
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (default: run until Ctrl+C)")
    p.add_argument("--sensors", action="store_true", help="only print the sensor readings; the robot does not move")
    a = p.parse_args(argv)
    from tdmclient import ClientAsync  # pip install tdmclient
    network = Network(robot["network"])
    stopping = []
    signal.signal(signal.SIGINT, lambda *_: stopping.append(True))  # Ctrl+C: stop the motors before leaving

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
                            print("raw", prox, ground, " network inputs", ["%.2f" % v for v in x])
                        else:
                            node.send_set_variables(commands(robot, network.step(x)))
                        due = max(due + robot["dt"], time.monotonic())
                        await client.sleep(max(0.001, due - time.monotonic()))
                finally:
                    await node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})
        client.run_async_program(run)
    print("Stopped.")
