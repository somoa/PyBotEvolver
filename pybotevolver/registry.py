"""Name-based component registry replacing Java reflection (``Factory`` / ``ClassSearchUtils``).

Components register under their simple class name. Look-ups accept fully qualified
Java names (``simulation.robot.sensors.NestSensor``) and apply the same legacy aliases
JBotEvolver used (``SimpleNestSensor`` -> ``NestSensor``, unknown ``*NNInput`` ->
``SensorNNInput``).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Type

_REGISTRIES: Dict[str, Dict[str, type]] = {}


def register(kind: str, *names: str) -> Callable[[type], type]:
    def deco(cls: type) -> type:
        reg = _REGISTRIES.setdefault(kind, {})
        for n in (cls.__name__,) + names:
            reg[n.lower()] = cls
        return cls
    return deco


def simple_name(name: str) -> str:
    return name.strip().split(".")[-1]


def lookup(kind: str, name: str, default: Optional[str] = None) -> type:
    _ensure_loaded()
    reg = _REGISTRIES.get(kind, {})
    n = simple_name(name)
    cls = reg.get(n.lower())
    if cls is None and n.startswith("Simple") and n.endswith("Sensor"):
        cls = reg.get(n[len("Simple"):].lower())
    if cls is None and default is not None:
        cls = reg.get(default.lower())
    if cls is None:
        known = ", ".join(sorted(c.__name__ for c in set(reg.values())))
        raise KeyError(f"Unknown {kind} '{name}'. Known: {known}")
    return cls


def available(kind: str) -> Dict[str, type]:
    _ensure_loaded()
    return {c.__name__: c for c in set(_REGISTRIES.get(kind, {}).values())}


_loaded = False


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    # import modules that register components
    from .sim import sensors, actuators, environments, robots, sim3d  # noqa: F401
    from .controllers import networks, nn_io, controllers  # noqa: F401
    from .evolution import evaluation, population, evolution, executor  # noqa: F401
