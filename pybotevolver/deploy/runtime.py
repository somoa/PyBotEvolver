"""Runs an exported controller with nothing but Python's standard library.

``pybotevolver export`` copies this file into the programs it writes, so it must not import
anything else from PyBotEvolver.
"""
import math


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-max(-500.0, min(500.0, x))))


ACTIVATIONS = {"sigmoid": _sigmoid, "tanh": math.tanh, "linear": lambda x: x, "relu": lambda x: max(0.0, x),
               "elu": lambda x: x if x > 0 else math.exp(x) - 1.0}


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class Network:
    """A trained network, described by plain numbers. ``kind`` is one of:

    * ``layers``: layers one after the other (``w``, ``b``, ``activation``), after subtracting ``mean``,
      multiplying by ``scale`` and limiting to +-``clip`` when these are given. With ``signed`` the last
      layer gives numbers from -1 to 1, which become 0 to 1.
    * ``ctrnn``: recurrent hidden neurons with a memory, then an output layer.
    """

    def __init__(self, spec):
        self.spec = spec
        self.reset()

    def reset(self):
        """Forget everything, as at the start of a trial."""
        if self.spec["kind"] == "ctrnn":
            self.h = [0.0] * len(self.spec["b_h"])
            self.out = [0.0] * len(self.spec["b_o"])

    def step(self, x):
        """Network inputs of one robot -> outputs between 0 and 1. Call it once per control step."""
        return self._ctrnn(x) if self.spec["kind"] == "ctrnn" else self._layers(x)

    def _layers(self, x):
        s = self.spec
        if "mean" in s:
            c = s["clip"]
            x = [max(-c, min(c, (v - m) * k)) for v, m, k in zip(x, s["mean"], s["scale"])]
        for layer in s["layers"]:
            f = ACTIVATIONS[layer["activation"]]
            x = [f(_dot(w, x) + b) for w, b in zip(layer["w"], layer["b"])]
        if s.get("signed"):
            x = [max(0.0, min(1.0, (v + 1.0) / 2.0)) for v in x]
        return x

    def _ctrnn(self, x):
        s, h = self.spec, self.h
        z = [_sigmoid(v + b) for v, b in zip(h, s["b_h"])]
        self.h = h = [v + (_dot(wi, x) + _dot(wh, z) - v) * k
                      for v, wi, wh, k in zip(h, s["w_ih"], s["w_hh"], s["rate"])]
        z = [_sigmoid(v + b) for v, b in zip(h, s["b_h"])]
        before = self.out if s["accumulate"] else [0.0] * len(self.out)
        self.out = [_sigmoid(_dot(w, z) + b + o) for w, b, o in zip(s["w_ho"], s["b_o"], before)]
        return self.out


# ---------------------------------------------------------------- from raw numbers to what the simulator gives
def infrared_distance(raw, curve):
    """Distance in cm of a white wall that gives this infrared reading. ``curve`` holds the three
    numbers m, x0 and c of raw = m (c - x0^2) / (d^2 - 2 x0 d + c)."""
    m, x0, c = curve
    if raw <= 0:
        return math.inf
    return x0 + math.sqrt(max(0.0, (c - x0 * x0) * (m / raw - 1.0)))


def closeness(distance, reach):
    """1 when touching, 0 at ``reach`` or beyond."""
    return max(0.0, min(1.0, 1.0 - distance / reach))


def brightest(ambient, contrast):
    """Ambient light readings, which fall as it gets brighter -> 1 for the brightest sensor, 0 for
    the darkest, or all 0 when they differ by less than ``contrast``."""
    low, high = min(ambient), max(ambient)
    if high - low < max(contrast, 1):
        return [0.0] * len(ambient)
    return [(high - a) / (high - low) for a in ambient]
