"""Neural network inputs (sensor -> neurons) and outputs (neurons -> actuator)."""
from __future__ import annotations

from typing import List

import numpy as np

from ..config import Args
from ..registry import register, lookup
from ..sim import actuators as act
from ..sim import sensors as sen


# ----------------------------------------------------------------------------- inputs
class NNInput:
    def __init__(self, sensor, args: Args = None):
        self.sensor = sensor
        sensor.enabled = True
        self.n = sensor.nn_values

    def values(self) -> np.ndarray:
        """(E, N, n)"""
        return self.sensor.readings[..., :self.n]


@register("nninput")
class SensorNNInput(NNInput):
    pass


@register("nninput")
class PositionNNInput(NNInput):
    def __init__(self, sensor, args=None):
        super().__init__(sensor, args)
        self.n = 2

    def values(self):
        w = self.sensor.world
        r = self.sensor.readings
        return np.stack([r[..., 0] / w.width + 0.5, r[..., 1] / w.height + 0.5], -1)


def build_inputs(robot, args: Args) -> List[NNInput]:
    spec = args.sub("inputs") if args is not None else None
    if spec is None or (len(spec) == 1 and spec.keys()[0].lower() == "auto"):
        out = []
        for s in robot.sensors:
            name = type(s).__name__.replace("Sensor", "NNInput")
            cls = lookup("nninput", name, default="SensorNNInput")
            out.append(cls(s))
        return out
    out = []
    for name in spec:
        a = spec.sub(name)
        cls = lookup("nninput", a.classname() or name, default="SensorNNInput")
        out.append(cls(robot.sensor_with_id(a.int("id", 0)), a))
    return out


# ----------------------------------------------------------------------------- outputs
class NNOutput:
    n = 1

    def __init__(self, actuator, args: Args = None):
        self.actuator = actuator

    def apply(self, values: np.ndarray) -> None:
        """values: (E, N, n) in [0,1]"""
        raise NotImplementedError


@register("nnoutput")
class TwoWheelNNOutput(NNOutput):
    n = 2

    def apply(self, v):
        self.actuator.set_wheel_values(v[..., 0], v[..., 1])


@register("nnoutput")
class PreyPickerNNOutput(NNOutput):
    def apply(self, v):
        self.actuator.status = np.where(v[..., 0] > 0.5, act.PICK, act.DROP).astype(np.int8)


@register("nnoutput")
class RobotColorNNOutput(NNOutput):
    def apply(self, v):
        x = v[..., 0]
        a = self.actuator
        a.color = np.where(x < 0.33, a.BLACK, np.where(x < 0.66, a.GREEN, a.RED))


@register("nnoutput")
class MultiNeuronRobotColorNNOutput(NNOutput):
    ORDER = None

    def __init__(self, actuator, args=None):
        super().__init__(actuator, args)
        self.n = args.int("numberofcolors", 4) if args is not None else 4

    def apply(self, v):
        a = self.actuator
        order = np.array([a.RED, a.GREEN, a.BLUE, a.LIGHT_GRAY, a.DARK_GRAY, a.YELLOW])
        a.color = order[np.argmax(v, axis=-1)]


@register("nnoutput")
class RobotRGBColorNNOutput(NNOutput):
    def __init__(self, actuator, args=None):
        super().__init__(actuator, args)
        self.channels = [i for i, on in enumerate(actuator.control) if on]
        self.n = len(self.channels)

    def apply(self, v):
        for k, ch in enumerate(self.channels):
            self.actuator.rgb[..., ch] = v[..., k]


@register("nnoutput")
class FixedNNOutput(NNOutput):
    """Wraps another output and always feeds it a constant ``value``."""

    def __init__(self, inner: NNOutput, value: float):
        self.inner = inner
        self.value = value
        self.n = inner.n

    def apply(self, v):
        self.inner.apply(np.full_like(v, self.value))


def build_outputs(robot, args: Args) -> List[NNOutput]:
    spec = args.sub("outputs") if args is not None else None
    if spec is None or (len(spec) == 1 and spec.keys()[0].lower() == "auto"):
        out = []
        for a in robot.actuators:
            name = type(a).__name__.replace("Actuator", "NNOutput")
            out.append(lookup("nnoutput", name)(a, Args()))
        return out
    out = []
    for name in spec:
        a = spec.sub(name)
        out.append(_create_output(robot, name, a))
    return out


def _create_output(robot, name: str, a: Args) -> NNOutput:
    cls_name = a.classname() or name
    if cls_name.endswith("FixedNNOutput"):
        value = a.float("value", 0.0)
        inner_name = [k for k in a.keys() if k.lower() not in ("classname", "value", "id")][0]
        return FixedNNOutput(_create_output(robot, inner_name, a.sub(inner_name)), value)
    cls = lookup("nnoutput", cls_name)
    return cls(robot.actuator_with_id(a.int("id", 0)), a)
