import importlib.util
import math
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from pybotevolver import load_config, make_simulator, parse_conf_string
from pybotevolver.cli import main
from pybotevolver.deploy import ExportError, aseba, describe, epuck2_driver, export_controller, thymio2_driver
from pybotevolver.deploy.export import fixed_point_error, python_program
from pybotevolver.deploy.runtime import Network, brightest, closeness, infrared_distance

THYMIO = ("P=(classname=ThymioProximitySensor,id=1),G=(classname=ThymioGroundSensor,id=2)", "Thymio2Robot")
EPUCK = ("P=(classname=EPuckProximitySensor,id=1),D=(classname=EPuckDistanceSensor,id=2),"
         "L=(classname=EPuckLightSensor,id=3)", "EPuck2Robot")
COLOUR = ",C=(classname=RobotRGBColorActuator,mode=gb,id=2)"


def config(robot, net="CTRNNMultilayer", actuators="", controller=None, extra="", hidden=4):
    controller = controller or (f"classname=NeuralNetworkController,network=(classname={net},hidden_nodes={hidden},"
                                f"inputs=auto,outputs=auto)")
    return parse_conf_string(f"""
--robots classname={robot[1]},num_robots=2,sensors=({robot[0]}),
  actuators=(W=(classname=TwoWheelActuator,id=1,max_speed=0.14){actuators})
--controllers {controller}
--environment classname=PhototaxisEnvironment,arena=1,width=1,height=1,min_distance=0.3,margin=0.1,steps=80
--random-seed 1 {extra}""")


def genome(cfg, seed=0, size=2.0):
    return np.random.default_rng(seed).normal(0, size, make_simulator(cfg, steps=1).genome_length)


def simulate(cfg, g):
    """Network inputs and outputs of robot 0 during a run in the simulator."""
    sim = make_simulator(cfg, seed=3, genome=g)
    xs, ys = [], []
    for _ in range(sim.steps):
        sim.sense()
        xs.append(np.concatenate([i.values()[0, 0] for i in sim.controller.inputs]))
        sim.controller.control_step()
        ys.append(sim.controller.network.propagate.__self__.out[0, 0].copy() if hasattr(sim.controller.network, "out")
                  else None)
        sim.act()
    return np.array(xs), ys


# ------------------------------------------------------------------------------------- the network
def test_recurrent_network_follows_the_simulator():
    cfg = config(EPUCK, actuators=COLOUR)
    g = genome(cfg)
    net = Network(describe(cfg, g)["network"])
    xs, ys = simulate(cfg, g)
    for x, y in zip(xs, ys):
        np.testing.assert_allclose(net.step(x.tolist()), y, atol=1e-9)


@pytest.mark.parametrize("net", ["CTRNNMultilayer", "MultilayerPerceptron", "Perceptron"])
@pytest.mark.parametrize("robot", [THYMIO, EPUCK])
def test_describe(net, robot):
    cfg = config(robot, net, COLOUR)
    r = describe(cfg, genome(cfg))  # raises if the network does not behave like the simulator's
    assert [a["device"] for a in r["actuators"]] == ["wheels", "colour"]
    assert r["actuators"][1]["channels"] == [1, 2]
    assert r["dt"] == pytest.approx(0.1)


def test_groups_and_rl_policies():
    torch = pytest.importorskip("torch")
    from pybotevolver.controllers.policies import TorchPolicy
    from pybotevolver.deploy.export import _check
    from pybotevolver.rl.ppo import ActorCritic
    torch.manual_seed(0)
    module = ActorCritic(9, 2, hidden=(16, 16), activation="elu")
    module.update_normalization(torch.rand(50, 9) * 3)
    p = TorchPolicy.from_module(module, 9, 2, 1, 1)
    robot = dict(network=p.spec(), sensors=[dict(values=9)])
    _check(robot, p, lambda x: p.act(x[None, None])[0, 0])
    with pytest.raises(aseba.CannotFit, match="RL"):
        aseba.FixedPoint(robot["network"])


def test_sb3_policy():
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    from stable_baselines3 import PPO, SAC
    from pybotevolver.controllers.policies import SB3Policy
    from pybotevolver.deploy.export import _check

    class Env(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (9,), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)

    p = SB3Policy.from_model(PPO("MlpPolicy", Env(), device="cpu"), 9, 2, 1, 1, deterministic=True)
    _check(dict(network=p.spec(), sensors=[dict(values=9)]), p, lambda x: p.act(x[None, None])[0, 0])
    p = SB3Policy.from_model(SAC("MlpPolicy", Env(), device="cpu", buffer_size=10), 9, 2, 1, 1)
    with pytest.raises(NotImplementedError, match="PPO"):
        p.spec()


def test_robot_groups_need_a_choice(tmp_path):
    policy = "policy=(classname=NetworkPolicy,network=(classname=Perceptron))"
    cfg = config(THYMIO, controller="classname=PolicyController,network=(inputs=auto,outputs=auto),"
                                    f"groups=(a=(robots=0,{policy}),b=(robots=1,{policy}))")
    g = genome(cfg)
    with pytest.raises(ExportError, match="--group: a, b"):
        describe(cfg, g)
    a, b = describe(cfg, g, "a"), describe(cfg, g, "b")
    assert a["network"] != b["network"]
    files = export_controller(cfg, g, group="b", output=str(tmp_path / "b.aesl"))
    assert "group b" in open(files[0]).read()


# ------------------------------------------------------------------------------------- what cannot be exported
def test_refuses_what_the_robot_does_not_have():
    cfg = config(("L=(classname=LightTypeSensor,id=1)", "Thymio2Robot"))
    with pytest.raises(ExportError, match="no LightTypeSensor.*ThymioProximitySensor"):
        describe(cfg, genome(cfg))
    cfg = config(THYMIO, actuators=",K=(classname=PreyPickerActuator,id=2)")
    with pytest.raises(ExportError, match="PreyPickerActuator"):
        describe(cfg, genome(cfg))
    cfg = config(("L=(classname=LightTypeSensor,id=1)", "DifferentialDriveRobot"))
    with pytest.raises(ExportError, match="DifferentialDriveRobot"):
        describe(cfg, genome(cfg))


def test_needs_a_trained_controller():
    with pytest.raises(ExportError, match="No trained controller"):
        describe(config(THYMIO))


def test_wrong_format():
    cfg = config(THYMIO)
    with pytest.raises(ExportError, match="aseba or python, not c"):
        export_controller(cfg, genome(cfg), format="c")


def test_warns_when_trained_too_fast():
    cfg = parse_conf_string(config(EPUCK).to_conf().replace("max_speed=0.14", "max_speed=0.3"))
    with pytest.warns(UserWarning, match="reaches 0.142 m/s"):
        describe(cfg, genome(cfg))


# ------------------------------------------------------------------------------------- readings
@pytest.mark.parametrize("curve", [thymio2_driver.INFRARED_CURVE, epuck2_driver.INFRARED_CURVE])
def test_infrared_curve_is_undone(curve):
    m, x0, c = curve
    for d in (0.5, 2, 5):
        assert infrared_distance(m * (c - x0 ** 2) / (d * d - 2 * x0 * d + c), curve) == pytest.approx(d)
    assert infrared_distance(0, curve) == math.inf and infrared_distance(2 * m, curve) == x0


def test_closeness_and_brightest():
    assert [closeness(d, 0.2) for d in (0, 0.1, 0.2, math.inf)] == [1, 0.5, 0, 0]
    assert brightest([3000, 2000, 2500], 100) == [0, 1, 0.5]
    assert brightest([3000, 2990, 3000], 100) == [0, 0, 0]


def test_epuck_light_sensor():
    sim = make_simulator(config(EPUCK), seed=0)
    w, sensor = sim.world, sim.robot.sensors[2]
    w.robot_pos[0, 0], w.robot_ori[0, 0], w.light_pos[0, 0] = (0, 0), 0.0, (0.0, 0.4)  # light on the left
    sensor.update()
    r = sensor.readings[0, 0]
    assert r.argmax() == 5 and r[5] == 1 and r.min() == 0  # prox5 looks to the left
    w.robot_ori[0, 0] = np.pi / 2
    sensor.update()
    assert sensor.readings[0, 0, 0] == pytest.approx(1) and sensor.readings[0, 0, 7] == pytest.approx(1)
    w.light_pos[0, 0] = (0, 3)
    sensor.update()
    assert (sensor.readings[0, 0] == 0).all()


# ------------------------------------------------------------------------------------- Thymio II
@pytest.mark.parametrize("net", ["CTRNNMultilayer", "MultilayerPerceptron", "Perceptron"])
def test_whole_numbers_are_close_enough(net):
    for seed in range(5):
        cfg = config(THYMIO, net, COLOUR)
        assert fixed_point_error(describe(cfg, genome(cfg, seed))) < 0.05


def test_slow_neurons_do_not_get_stuck():
    slow = dict(kind="ctrnn", w_ih=[[1.0]], w_hh=[[0.0]], b_h=[0.0], rate=[0.2 / 31.6], w_ho=[[1.0]], b_o=[0.0],
                accumulate=False)
    net, whole = Network(slow), aseba.FixedPoint(slow)
    for _ in range(600):
        net.step([0.2]), whole.step([819])
    assert net.h[0] > 0.19
    assert whole.h[0] / 2 ** whole.hidden[0].q == pytest.approx(net.h[0], abs=0.01)


def test_aseba_program(tmp_path):
    cfg = config(THYMIO, actuators=COLOUR)
    path, = export_controller(cfg, genome(cfg), output=str(tmp_path / "x" / "t.aesl"))
    text = open(path).read()
    code = ET.fromstring(re.sub(r"<!DOCTYPE.*?>", "", text)).find("node").text
    names = re.findall(r"^var (\w+)", code, flags=re.M)
    assert len(names) == len(set(names))
    keywords = {"when", "emit", "for", "in", "step", "do", "call", "sub", "callsub", "onevent", "abs", "return", "const",
                "var", "if", "then", "else", "elseif", "end", "while", "or", "and", "not"}
    assert not keywords & set(names)
    numbers = [int(v) for v in re.findall(r"-?\d+", re.sub(r"#.*", "", code))]
    assert min(numbers) >= -32768 and max(numbers) <= 32767
    opened = len(re.findall(r"^\s*(?:if|for|while|when)\b", code, flags=re.M))
    assert opened == len(re.findall(r"^\s*end$", code, flags=re.M))
    assert "onevent prox\n" in code and "motor.left.target" in code and "leds.top(0, out[2] / 128, out[3] / 128)" in code


def test_other_time_steps_use_the_timer():
    cfg = config(THYMIO, extra="--simulator time_delta=0.05")
    code = aseba.program(describe(cfg, genome(cfg)))
    assert "timer.period[0] = 50" in code and "onevent timer0" in code


def test_big_networks_fall_back_to_the_computer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = config(THYMIO, hidden=20)
    with pytest.warns(UserWarning, match="variables"):
        assert export_controller(cfg, genome(cfg)) == ["thymio2_controller.py"]
    with pytest.raises(ExportError, match="--format python"):
        export_controller(cfg, genome(cfg), format="aseba")


# ------------------------------------------------------------------------------------- the programs for a computer
def load(path):
    spec = importlib.util.spec_from_file_location("exported", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_thymio_program(tmp_path):
    cfg = config(THYMIO, actuators=COLOUR)
    path, = export_controller(cfg, genome(cfg), format="python", output=str(tmp_path / "t.py"))
    subprocess.run([sys.executable, "-I", path, "--help"], check=True, capture_output=True)
    m = load(path)
    x = m.network_inputs(m.ROBOT, [0, 0, 4600, 1300, 0, 0, 0], [100, 900])
    assert x[2] > 0.99 and 0 < x[3] < 0.2 and x[7:] == [1, 0] and sum(x[:2]) == 0
    c = m.commands(m.ROBOT, [1.0, 0.25, 0.5, 1.0])
    assert c == {"motor.left.target": [422], "motor.right.target": [-211], "leds.top": [0, 16, 32]}


class FakeThymio:
    """The robot's side of the USB cable, following the Aseba protocol."""
    VARIABLES = [("_id", 1), ("event.source", 1), ("button.center", 1), ("prox.horizontal", 7),
                 ("prox.ground.delta", 2), ("motor.left.target", 1), ("motor.right.target", 1), ("leds.top", 3)]

    def __init__(self, **values):
        self.memory, self.out, self.orders, self.mute = [0] * 17, b"", [], False
        for name, v in values.items():
            self.set(name.replace("_", "."), v)

    def place(self, name):
        names = [n for n, _ in self.VARIABLES]
        return sum(k for _, k in self.VARIABLES[:names.index(name)])

    def set(self, name, values):
        self.memory[self.place(name):self.place(name) + len(values)] = values

    def reply(self, kind, data):
        self.out += struct.pack("<3H", len(data), 42, kind) + data

    def write(self, data):
        length, sender, kind = struct.unpack_from("<3H", data)
        assert len(data) == 6 + length and sender == 1
        numbers = struct.unpack_from(f"<{length // 2}h", data, 6)
        if self.mute:
            return
        if kind == 0xA011:    # list nodes
            self.reply(0x900C, struct.pack("<H", 5))
            return
        if kind == 0xA00C:    # set variables
            self.memory[numbers[1]:numbers[1] + len(numbers) - 2] = numbers[2:]
            self.orders.append(numbers[1:])
        assert numbers[0] == 42
        if kind == 0xA010:    # describe yourself
            self.reply(0x9000, b"\x09thymio-II" + struct.pack("<7H", 5, 1534, 32, 620, len(self.VARIABLES), 1, 0))
            for name, k in self.VARIABLES:
                self.reply(0x9001, struct.pack("<HB", k, len(name)) + name.encode())
            self.reply(0x9002, b"\x04prox\x01x")
        elif kind == 0xA00B:  # get variables
            self.reply(0x0007, struct.pack("<h", 3))  # an event of a program on the robot comes in between
            self.reply(0x9005, struct.pack(f"<H{numbers[2]}h", numbers[1],
                                           *self.memory[numbers[1]:numbers[1] + numbers[2]]))

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        return data


def thymio_program(tmp_path, actuators=COLOUR):
    cfg = config(THYMIO, actuators=actuators)
    path, = export_controller(cfg, genome(cfg), format="python", output=str(tmp_path / "t.py"))
    return path, load(path)


def test_thymio_over_usb(tmp_path, capsys):
    _, m = thymio_program(tmp_path)
    m.ROBOT["dt"] = 0.01
    readings = [0, 0, 4600, 1300, 0, 0, 0], [-3, 900]  # the ground sensors can read just below zero
    port = FakeThymio(prox_horizontal=readings[0], prox_ground_delta=readings[1])
    thymio = m.ThymioUSB(port)
    assert thymio["prox.horizontal"] == readings[0] and thymio["prox.ground.delta"] == readings[1]
    steps, _ = m.run_usb(m.ROBOT, thymio, seconds=0.05)
    assert steps == len(port.orders) // 3
    left, right = port.place("motor.left.target"), port.place("motor.right.target")
    expected = m.commands(m.ROBOT, m.Network(m.ROBOT["network"]).step(m.network_inputs(m.ROBOT, *readings)))
    assert port.orders[:3] == [(left, *expected["motor.left.target"]), (right, *expected["motor.right.target"]),
                               (port.place("leds.top"), *expected["leds.top"])]
    assert len(port.orders) > 6 and port.orders[-2:] == [(left, 0), (right, 0)]  # stops at the end
    port.orders.clear()
    m.run_usb(m.ROBOT, thymio, seconds=0.03, only_sensors=True)
    assert port.orders == [(left, 0), (right, 0)] and "network inputs" in capsys.readouterr().out


def test_thymio_over_usb_waits_for_the_button(tmp_path):
    _, m = thymio_program(tmp_path)
    port, stopping = FakeThymio(), []
    thymio = m.ThymioUSB(port)
    waited = []

    def sleep(seconds, sleep=m.time.sleep):
        waited.append(len(port.orders))
        if len(waited) == 3:
            port.set("button.center", [1])
        if len(waited) == 5:
            stopping.append(True)
    m.time = type("Time", (), dict(monotonic=m.time.monotonic, sleep=staticmethod(sleep)))
    m.run_usb(m.ROBOT, thymio, button=True, stopping=stopping)
    assert waited[:4] == [0, 0, 0, 3]  # no orders before the button, one set of three per step after it


def test_thymio_over_usb_counts_late_steps(tmp_path):
    _, m = thymio_program(tmp_path)
    m.ROBOT["dt"] = 0.05
    port = FakeThymio()
    thymio, commands, calls = m.ThymioUSB(port), m.commands, []

    def slow(*a, sleep=m.time.sleep):
        calls.append(a)
        sleep(0.12 if len(calls) == 2 else 0)
        return commands(*a)
    m.commands = slow
    steps, late = m.run_usb(m.ROBOT, thymio, seconds=0.4)
    assert steps == len(calls) and late == 1


def test_thymio_over_usb_silence_is_reported(tmp_path):
    _, m = thymio_program(tmp_path)
    port = FakeThymio()
    port.mute = True
    with pytest.raises(IOError, match="does not answer"):
        m.ThymioUSB(port)
    port.mute = False
    thymio = m.ThymioUSB(port)
    port.out, port.mute = b"", True  # the cable comes loose
    with pytest.raises(IOError, match="does not answer"):
        m.run_usb(m.ROBOT, thymio, seconds=1)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pseudo terminal")
@pytest.mark.parametrize("sig", ["SIGINT", "SIGTERM", "SIGHUP"])
def test_thymio_over_usb_stops_when_told(tmp_path, sig):
    """The whole program as a user runs it, on a serial port with an imitated robot behind it."""
    pytest.importorskip("serial")
    import os
    import pty
    import select
    import signal
    import time
    import tty
    path, m = thymio_program(tmp_path)
    robot, end = pty.openpty()
    tty.setraw(end)
    port, data, sent = FakeThymio(prox_horizontal=[0, 0, 3000, 0, 0, 0, 0]), b"", False
    program = subprocess.Popen([sys.executable, "-I", path, "--usb", os.ttyname(end)], stdout=subprocess.PIPE, text=True)
    give_up = time.monotonic() + 20
    try:
        while program.poll() is None and time.monotonic() < give_up:
            if select.select([robot], [], [], 0.05)[0]:
                data += os.read(robot, 1000)
            while len(data) >= 6 and len(data) >= 6 + data[0] + 256 * data[1]:
                n = 6 + data[0] + 256 * data[1]
                port.write(data[:n])
                data = data[n:]
            os.write(robot, port.read(len(port.out)))
            if len(port.orders) > 6 and not sent:
                sent = True
                program.send_signal(getattr(signal, sig))
        assert program.poll() == 0 and program.stdout.read().endswith("late.\nStopped.\n")
    finally:
        program.kill()
        os.close(robot)
        os.close(end)
    assert [v for _, v in port.orders[-2:]] == [0, 0] and any(any(o[1:]) for o in port.orders)


class FakeEPuck2:
    """The e-puck2 side of the serial link, following Asercom2.c of the robot's firmware."""

    def __init__(self, infrared, ambient, mm):
        self.values = dict(N=infrared, O=ambient, tof=[mm])
        self.out, self.speeds, self.colours = b"", [], []

    def write(self, data):
        data = list(data)
        while data:
            c = data.pop(0)
            if c == 0:
                continue
            code = 256 - c
            if code == ord("D"):
                self.speeds.append(struct.unpack("<hh", bytes(data[:4])))
                del data[:4]
            elif code == 0x0A:
                self.colours.append(data[:12])
                del data[:12]
            else:
                v = self.values[{0x0D: "tof"}.get(code) or chr(code)]
                self.out += struct.pack(f"<{len(v)}H", *v)

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        return data


def test_epuck_program(tmp_path):
    cfg = config(EPUCK, actuators=COLOUR)
    path, = export_controller(cfg, genome(cfg), output=str(tmp_path / "e.py"))
    subprocess.run([sys.executable, "-I", path, "--help"], check=True, capture_output=True)
    m = load(path)
    m.ROBOT["dt"] = 0.01
    port = FakeEPuck2([0, 0, 300, 0, 0, 0, 0, 4000], [3500, 3500, 3500, 3500, 3500, 1500, 2500, 3500], 1000)
    m.run(m.ROBOT, m.EPuck2(port), seconds=0.1)
    assert len(port.speeds) > 3 and port.speeds[-1] == (0, 0)  # stops at the end
    x = m.network_inputs(m.ROBOT, *m.EPuck2(port).read())
    assert x[7] == pytest.approx(1 - 0.3 / 6) and 0.4 < x[2] < 0.6                # infrared
    assert x[8] == 0.5 and x[9:] == [0, 0, 0, 0, 0, 1, 0.5, 0]                    # distance, light
    net = m.Network(m.ROBOT["network"])
    y = net.step(x)
    assert port.speeds[0][0] == pytest.approx((y[0] - 0.5) * 2 * 0.14 / (math.pi * 0.041) * 1000, abs=1)
    assert port.colours[0] == [0, round(100 * y[2]), round(100 * y[3])] * 4


def test_epuck_silence_is_reported():
    class Silent(FakeEPuck2):
        def read(self, n):
            return b""
    with pytest.raises(IOError, match="selector"):
        epuck2_driver.EPuck2(Silent([0] * 8, [0] * 8, 0)).read()


# ------------------------------------------------------------------------------------- C
@pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")
@pytest.mark.parametrize("net", ["CTRNNMultilayer", "MultilayerPerceptron", "rl"])
def test_c_code_gives_the_same_numbers(tmp_path, net):
    cfg = config(EPUCK, net if net != "rl" else "Perceptron")
    robot = describe(cfg, genome(cfg))
    if net == "rl":
        rng = np.random.default_rng(0)
        robot["network"] = dict(kind="layers", signed=True, mean=[0.1] * 17, scale=[3.0] * 17, clip=2.0, layers=[
            dict(w=rng.normal(size=(6, 17)).tolist(), b=[0.0] * 6, activation="tanh"),
            dict(w=rng.normal(size=(6, 6)).tolist(), b=[0.1] * 6, activation="elu"),
            dict(w=rng.normal(size=(2, 6)).tolist(), b=[0.0] * 2, activation="linear")])
    from pybotevolver.deploy import ccode
    for name, text in ccode.network(robot["network"], 17, 2, "t").items():
        (tmp_path / name).write_text(text)
    (tmp_path / "t.c").write_text("""#include <stdio.h>
#include "controller.h"
int main(void) { float x[CONTROLLER_INPUTS], y[CONTROLLER_OUTPUTS]; controller_reset();
  while (1) { for (int i = 0; i < CONTROLLER_INPUTS; i++) if (scanf("%f", x + i) != 1) return 0;
    controller_step(x, y); for (int i = 0; i < CONTROLLER_OUTPUTS; i++) printf("%f ", y[i]); printf("\\n"); } }""")
    subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-o", "t", "t.c", "controller.c", "-lm"],
                   cwd=tmp_path, check=True)
    xs = np.random.default_rng(1).random((40, 17))
    out = subprocess.run([str(tmp_path / "t")], input="\n".join(" ".join(map(str, x)) for x in xs), text=True,
                         capture_output=True, check=True).stdout
    python = Network(robot["network"])
    np.testing.assert_allclose(np.loadtxt(out.splitlines()), [python.step(x.tolist()) for x in xs], atol=2e-5)


def test_c_folder(tmp_path):
    cfg = config(EPUCK, actuators=COLOUR)
    files = export_controller(cfg, genome(cfg), format="c", output=str(tmp_path / "c"))
    assert sorted(f.split("/")[-1] for f in files) == ["Makefile", "controller.c", "controller.h", "main.c"]
    text = open(tmp_path / "c" / "main.c").read()
    assert "VL53L0X_start" in text and "light(&input[9])" in text and "set_rgb_led(i, 0, lroundf" in text


# ------------------------------------------------------------------------------------- command line and examples
def test_command_line(tmp_path, example, capsys):
    out = tmp_path / "run"
    main(["evolve", example("thymio_explore.conf"), "--output", str(out), "--quiet", "--workers", "1", "--set",
          "--population +generations=2,size=6,episodes=1 --environment +steps=20"])
    main(["export", str(out), "--format", "python", "--output", str(tmp_path / "t.py")])
    assert "Wrote" in capsys.readouterr().out
    main(["export", str(out), "--generation", "0", "--output", str(tmp_path / "e.py"), "--format", "python"])
    with pytest.raises(SystemExit, match="No generation 9"):
        main(["export", str(out), "--generation", "9"])
    with pytest.raises(SystemExit, match="not c"):
        main(["export", str(out), "--format", "c"])


@pytest.mark.parametrize("name", ["thymio_explore.conf", "epuck2_light.conf"])
def test_examples_can_be_exported(example, name):
    cfg = load_config(example(name))
    assert "def step" in python_program(describe(cfg, genome(cfg)), "t")


def test_exploration_fitness(example):
    from pybotevolver.evolution.evaluation import create_evaluation
    cfg = load_config(example("thymio_explore.conf"), "--environment +width=1,height=1,steps=4 --robots +num_robots=2")
    sim = make_simulator(cfg, seed=0)
    ev, w = create_evaluation(sim, cfg["--evaluation"]), sim.world
    w.collided[:] = False
    w.robot_pos[0] = [(-0.4, -0.4), (-0.4, -0.4)]
    ev.update(sim)
    assert ev.fitness()[0] == pytest.approx(1 / 25)
    ev.update(sim)  # nothing new
    w.robot_pos[0, 1] = (0.4, 0.4)
    w.collided[0, 0] = True  # one of two robots, one of four steps, wall_penalty=1
    ev.update(sim)
    assert ev.fitness()[0] == pytest.approx(2 / 25 - 1 / 8)
    np.testing.assert_allclose(ev.robot_fitness()[0], [2 / 25 - 1 / 4, 2 / 25])
