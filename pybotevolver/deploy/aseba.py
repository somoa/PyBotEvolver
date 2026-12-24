"""Writes a controller as an Aseba program that runs on the Thymio II itself.

The robot's processor only knows 16-bit whole numbers and has room for 512 variables and 1534 words
of program, so the network is computed in fixed point: inputs and neuron outputs count in 1/4096, and
the sums that enter the neurons in 1 / 2^q, with q as large as the weights allow. :class:`FixedPoint`
does the same arithmetic in Python, to choose the scales and to measure the error before anything is
written.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List
from xml.sax.saxutils import escape

from . import thymio2_driver as thymio
from .runtime import closeness, infrared_distance

ONE = 4096                       # 1.0 for inputs and neuron outputs
TABLE = [int(round(ONE / (1 + math.exp(-i / 4)))) for i in range(33)]  # sigmoid from 0 to 8
MAX_VARIABLES, MAX_WORDS = 512, 1534
RAW_STEP, RAW_ENTRIES = 64, 72   # the infrared table covers raw readings up to 4544


class CannotFit(ValueError):
    """The network is of a kind, or a size, that the Thymio cannot run by itself."""


def _int16(v: int) -> int:
    if not -32768 <= v <= 32767:
        raise OverflowError("a number left the 16-bit range")
    return v


def _div(a: int, b: int) -> int:
    """Whole division as Aseba does it, towards zero."""
    return -(-a // b) if a < 0 else a // b


def _scale(bound: float) -> int:
    """The most detailed scale at which numbers up to ``bound``, and their differences, fit."""
    q = 9
    while q > 2 and bound * 2 ** q > 16000:
        q -= 1
    if bound * 2 ** q > 16000:
        raise CannotFit("the weights of this network are too large for the Thymio's 16-bit numbers")
    return q


class Neuron:
    """The weights and bias of one neuron as 16-bit numbers. Its sums count in 1 / 2^q, and
    ``shift`` is what ``math.dot`` needs to get there."""

    def __init__(self, weights: List[float], bias: float, bound: float):
        self.q = q = _scale(bound)
        self.bias, self.cell = _int16(int(round(bias * 2 ** q))), 2 ** (q - 2)
        big, total = max(map(abs, weights), default=0.0), sum(map(abs, weights))
        s = 0
        while s < 14 and big * 2 ** (s + 1) < 32767 and total * 2 ** (s + 1) * ONE < 2 ** 31:
            s += 1
        self.w, self.shift = [int(round(v * 2 ** s)) for v in weights], s + 12 - q

    def dot(self, x: List[int]) -> int:
        return _int16(sum(a * b for a, b in zip(self.w, x)) >> self.shift)

    def squash(self, u: int) -> int:
        """The sigmoid, by interpolation in the table. A cell of the table is 0.25 wide."""
        a = abs(_int16(u))
        if a >= 32 * self.cell:
            y = TABLE[32]
        else:
            i, r = a // self.cell, a % self.cell
            y = TABLE[i] + (TABLE[i + 1] - TABLE[i]) * r // self.cell
        return y if u >= 0 else ONE - y


class FixedPoint:
    """The network as the Thymio computes it. ``step`` takes and gives whole numbers (4096 is 1)."""

    def __init__(self, spec: Dict):
        self.recurrent = spec["kind"] == "ctrnn"
        if not self.recurrent and (spec["kind"] != "layers" or "mean" in spec or spec.get("signed")
                                   or any(layer["activation"] != "sigmoid" for layer in spec["layers"])):
            raise CannotFit("only evolved networks run on the Thymio itself, not policies trained with RL")
        if self.recurrent:
            self.hidden, self.fine, self.num, self.den = [], [], [], []
            for wi, wh, b, k in zip(spec["w_ih"], spec["w_hh"], spec["b_h"], spec["rate"]):
                state = sum(map(abs, wi + wh))
                if k > 1:  # overshoots its input
                    state *= min(k / (2 - k), 8) if k < 2 else 8
                n = Neuron(wi + wh, b, max(state * max(k, 1), (state + abs(b)) / 2))
                # change = (sum - h) * rate * fine, whose remainder is kept so that slow neurons do not get stuck
                f = 0
                while f < 12 and 2 * state * 2 ** n.q * k * 2 ** (f + 1) < 16000:
                    f += 1
                d = 14
                while k * 2 ** f * 2 ** d > 32767:
                    d -= 1
                self.hidden.append(n), self.fine.append(2 ** f), self.den.append(2 ** d)
                self.num.append(int(round(k * 2 ** f * 2 ** d)))
            self.outputs = [Neuron(w, b, (sum(map(abs, w)) + abs(b) + 1) / 2) for w, b in zip(spec["w_ho"], spec["b_o"])]
            self.accumulate = spec["accumulate"]
        else:
            self.layers = [[Neuron(w, b, (sum(map(abs, w)) + abs(b)) / 2) for w, b in zip(layer["w"], layer["b"])]
                           for layer in spec["layers"]]
        self.reset()

    def reset(self) -> None:
        if self.recurrent:
            self.h, self.rest = [0] * len(self.hidden), [0] * len(self.hidden)
            self.z = [n.squash(n.bias) for n in self.hidden]
            self.out = [0] * len(self.outputs)

    def step(self, x: List[int]) -> List[int]:
        if not self.recurrent:
            for layer in self.layers:
                x = [n.squash(n.dot(x) + n.bias) for n in layer]
            return x
        s = x + self.z
        for i, total in enumerate([n.dot(s) for n in self.hidden]):
            change = _int16(_div(_int16(total - self.h[i]) * self.num[i], self.den[i]))
            rest = _int16(self.rest[i] + change)
            dh = _div(rest, self.fine[i])
            self.h[i] = _int16(self.h[i] + dh)
            self.rest[i] = rest - _int16(dh * self.fine[i])
        self.z = [n.squash(h + n.bias) for n, h in zip(self.hidden, self.h)]
        self.out = [n.squash(_int16(n.dot(self.z) + n.bias) + (o // (1024 // n.cell) if self.accumulate else 0))
                    for n, o in zip(self.outputs, self.out)]
        return self.out


# ------------------------------------------------------------------------------------- the program
def _array(name: str, values: List[int]) -> str:
    return f"var {name}[{len(values)}] = [{', '.join(map(str, values))}]"


class _Program:
    def __init__(self, robot: Dict, net: FixedPoint, title: str):
        self.robot, self.net = robot, net
        self.vars: List[str] = []
        self.text = self._write(title)

    def _neurons(self, name: str, neurons: List[Neuron], x: str) -> List[str]:
        """Declares the numbers of some neurons and returns the code that puts their sums in u."""
        self.vars += [_array(f"{name}{i}", n.w) for i, n in enumerate(neurons)]
        self.vars += [_array(f"bias_{name}", [n.bias for n in neurons]),
                      _array(f"cell_{name}", [n.cell for n in neurons])]
        return [f"call math.dot(u[{i}], {name}{i}, {x}, {n.shift})" for i, n in enumerate(neurons)]

    @staticmethod
    def _squash(name: str, n: int) -> List[str]:
        return [f"cell[0:{n - 1}] = cell_{name}", f"n = {n}", "callsub squash"]

    def _write(self, title: str) -> str:
        net, n = self.net, sum(s["values"] for s in self.robot["sensors"])
        sizes = [len(net.hidden), len(net.outputs)] if net.recurrent else [len(layer) for layer in net.layers]
        self.vars += [_array("sigmoid", TABLE), f"var u[{max(sizes)}]", f"var y[{max(sizes)}]", f"var cell[{max(sizes)}]",
                      "var n", "var i", "var k", "var a", "var running = 0"]
        setup: List[str] = []
        if net.recurrent:
            b, c = sizes
            # s holds the inputs followed by the hidden neurons, as the rows of weights expect
            self.vars += [f"var s[{n + b}]", f"var h[{b}]", f"var rest[{b}]", f"var change[{b}]",
                          _array("fine", net.fine), _array("num", net.num), _array("den", net.den), f"var out[{c}]"]
            hidden, z = f"0:{b - 1}", f"s[{n}:{n + b - 1}]"
            squash = [f"call math.add(u[{hidden}], h, bias_w)"] + self._squash("w", b) + [f"{z} = y[{hidden}]"]
            setup = ["call math.fill(h, 0)", "call math.fill(rest, 0)", "call math.fill(out, 0)"] + squash
            body = ["# hidden neurons: move towards their input, each at its own rate"]
            body += self._neurons("w", net.hidden, "s")
            body += [f"call math.sub(change, u[{hidden}], h)", "call math.muldiv(change, change, num, den)",
                     "call math.add(rest, rest, change)", "call math.div(change, rest, fine)",
                     "call math.add(h, h, change)", "call math.mul(change, change, fine)",
                     "call math.sub(rest, rest, change)"] + squash
            body += ["# output neurons"] + self._neurons("o", net.outputs, z)
            before = " + out[i] / (1024 / cell_o[i])" if net.accumulate else ""
            body += [f"for i in 0:{c - 1} do", f"\tu[i] = u[i] + bias_o[i]{before}", "end"]
            body += self._squash("o", c) + [f"out = y[0:{c - 1}]"]
            result = "out"
        else:
            self.vars += [f"var s[{n}]"]
            body, x, result = [], "s", "y"
            for k, layer in enumerate(net.layers):
                m, name = len(layer), f"w{k}_"
                body += [f"# layer {k + 1}"] + self._neurons(name, layer, x)
                body += [f"call math.add(u[0:{m - 1}], u[0:{m - 1}], bias_{name})"] + self._squash(name, m)
                if k < len(net.layers) - 1:  # y is about to be used again
                    x = f"z{k}"
                    self.vars += [f"var {x}[{m}]"]
                    body += [f"{x} = y[0:{m - 1}]"]

        # the infrared sensors are read 10 times per second, which suits the usual step of 0.1 s
        dt = int(round(self.robot["dt"] * 1000))
        event = "prox" if dt == 100 else "timer0"
        sense, act = self._sense(), self._act(result)
        lines = [f"# {line}" for line in title.splitlines()] + [
            "# Press the centre button to start and to stop. The top light is green when it starts and red when it stops.",
            "# Whole numbers only: 4096 stands for 1 in the inputs and outputs of the neurons.", ""]
        lines += self.vars + ["", "motor.left.target = 0", "motor.right.target = 0", "call leds.top(8, 0, 0)"]
        if event == "timer0":
            lines += [f"timer.period[0] = {dt}"]
        lines += ["", "# u -> y: the sigmoid of the first n numbers, by interpolation in the table",
                  "sub squash", "i = 0", "while i < n do", "\ta = abs(u[i])", "\tif a >= 32 * cell[i] then",
                  "\t\ta = sigmoid[32]", "\telse", "\t\tk = a / cell[i]",
                  "\t\ta = sigmoid[k] + (sigmoid[k + 1] - sigmoid[k]) * (a % cell[i]) / cell[i]", "\tend",
                  "\tif u[i] < 0 then", f"\t\ta = {ONE} - a", "\tend", "\ty[i] = a", "\ti++", "end", "",
                  "onevent button.center", "if button.center == 1 then", "\trunning = 1 - running",
                  "\tif running == 1 then"] + ["\t\t" + s for s in setup] + [
                  "\t\tcall leds.top(0, 16, 0)", "\telse", "\t\tmotor.left.target = 0", "\t\tmotor.right.target = 0",
                  "\t\tcall leds.top(8, 0, 0)", "\tend", "end", "", f"onevent {event}", "if running == 1 then"]
        lines += ["\t" + s for s in sense + body + act] + ["end"]
        return "\n".join(lines) + "\n"

    def _sense(self) -> List[str]:
        out, k = [], 0
        for sensor in self.robot["sensors"]:
            m = sensor["values"]
            if sensor["device"] == "infrared":
                name = f"near{k}"
                self.vars.append(_array(name, infrared_table(sensor["range"])))
                last = RAW_STEP * (RAW_ENTRIES - 1)
                out += ["# infrared readings -> closeness, by interpolation in the table", f"for i in 0:{m - 1} do",
                        "\ta = prox.horizontal[i]", f"\tif a >= {last} then", f"\t\ta = {last - 1}", "\tend",
                        "\tif a < 0 then", "\t\ta = 0", "\tend", f"\tk = a / {RAW_STEP}",
                        f"\ts[i{f' + {k}' if k else ''}] = {name}[k] + ({name}[k + 1] - {name}[k]) * "
                        f"(a % {RAW_STEP}) / {RAW_STEP}", "end"]
            else:
                out += [f"for i in 0:{m - 1} do", f"\ts[i{f' + {k}' if k else ''}] = 0",
                        f"\tif prox.ground.delta[i] < {thymio.DARK_FLOOR} then  # a dark floor is the nest",
                        f"\t\ts[i{f' + {k}' if k else ''}] = {ONE}", "\tend", "end"]
            k += m
        return out

    def _act(self, y: str) -> List[str]:
        out, k = ["# outputs -> motors and light"], 0
        for actuator in self.robot["actuators"]:
            if actuator["device"] == "wheels":
                units = min(thymio.MAX_UNITS, int(round(actuator["speed"] * thymio.UNITS_PER_METRE)))
                for side in ("left", "right"):
                    out += [f"a = {y}[{k}] - {ONE // 2}",
                            f"call math.muldiv(motor.{side}.target, a, {units}, {ONE // 2})"]
                    k += 1
            else:
                top = ["0", "0", "0"]
                for channel in actuator["channels"]:
                    top[channel] = f"{y}[{k}] / {ONE // 32}"
                    k += 1
                out.append(f"call leds.top({', '.join(top)})")
        return out


def infrared_table(reach: float) -> List[int]:
    return [int(round(ONE * closeness(infrared_distance(i * RAW_STEP, thymio.INFRARED_CURVE) / 100, reach)))
            for i in range(RAW_ENTRIES)]


def _size(text: str):
    """Variables the program needs, and its length in words, both estimated a little too high. Measured
    against the real compiler for networks of many sizes."""
    lines = [line.split("#")[0] for line in text.splitlines()]
    variables, words = 30, 0  # Aseba needs some variables for its own use
    for line in lines:
        m = re.match(r"var \w+(?:\[(\d+)\])?(?: = \[?([^\]]*))?", line)
        if m:
            variables += int(m[1] or 1)
            words += sum(2 if -2048 <= int(v) < 2048 else 3 for v in (m[2] or "").split(",") if v)
        else:
            words += 1.2 * len(re.findall(r"[\w.]+|[-+*/%<>=]+", line))
    return variables, int(words)


def program(robot: Dict, title: str = "") -> str:
    """The Aseba source of a controller. Raises :class:`CannotFit` when the robot cannot hold it."""
    text = _Program(robot, FixedPoint(robot["network"]), title).text
    variables, words = _size(text)
    if variables > MAX_VARIABLES or words > MAX_WORDS - 40:  # the estimate can be a little low
        raise CannotFit(f"this controller needs about {variables} variables and {words} words of program, and a "
                        f"Thymio has {MAX_VARIABLES} and {MAX_WORDS}")
    return text


def aesl(source: str) -> str:
    """The source as a file that Aseba Studio (in Thymio Suite) opens."""
    return ('<!DOCTYPE aesl-source>\n<network>\n\n\n<!--list of global events-->\n\n\n<!--list of constants-->\n\n\n'
            '<!--show keywords state-->\n<keywords flag="true"/>\n\n\n<!--node thymio-II-->\n'
            f'<node nodeId="1" name="thymio-II">{escape(source)}</node>\n\n\n</network>\n')
