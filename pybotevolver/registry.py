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


def no_old_methods(cls: type, **renamed: str) -> None:
    """Refuse a class written for version 0.1 whose methods have other names now: they would never be called."""
    for old, new in renamed.items():
        if old in vars(cls):
            raise TypeError(f"{cls.__name__}.{old} is now called {new}. Rename the method")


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
    from .sim import sensors, actuators, environments, robots, sim3d, thymio, epuck, kilobot, crazyflie, swarm  # noqa: F401
    from .controllers import networks, graph, nn_io, controllers, policies  # noqa: F401
    from .evolution import evaluation, behaviour, population, diversity, cmaes, neat, evolution, executor  # noqa: F401
    from .evolution import swarm as _swarm_tasks  # noqa: F401


_plugins_loaded: set = set()


def plugin_entries(config) -> list:
    section = config.get("--plugins") if hasattr(config, "get") else None
    if section is None:
        return []
    raw = getattr(section, "raw", None) or section.to_string()
    return [e.strip() for e in raw.replace(";", ",").split(",") if e.strip() and "=" not in e]


def resolve_plugin_path(entry: str, base: str) -> str:
    import os
    if os.path.isabs(entry):
        return entry
    for p in (os.path.join(base, entry), os.path.abspath(entry)):
        if os.path.exists(p):
            return os.path.abspath(p)
    return os.path.join(base, entry)


def absolute_plugins(config) -> list:
    """The ``--plugins`` of an experiment with the files as absolute paths, for a copy in another folder.
    Paths with spaces cannot be written in an experiment file, so those entries stay as they are."""
    import os
    base = os.path.dirname(os.path.abspath(config.source)) if config.source else os.getcwd()
    full = [resolve_plugin_path(e, base) if e.endswith(".py") else e for e in plugin_entries(config)]
    return [e if len(path.split()) > 1 else path for e, path in zip(plugin_entries(config), full)]


def load_plugins(config) -> None:
    """Import the user modules named in the ``--plugins`` section so that the
    components they register can be used in the experiment.

    Entries are comma separated module names (``mytasks.sensors``) or paths to ``.py``
    files, relative to the experiment file's folder or the current folder.
    """
    import importlib
    import importlib.util
    import os
    import sys
    import zlib

    base = os.path.dirname(os.path.abspath(config.source)) if getattr(config, "source", None) else os.getcwd()
    for entry in plugin_entries(config):
        path = resolve_plugin_path(entry, base) if entry.endswith(".py") else None
        if (path or entry) in _plugins_loaded:
            continue
        if path:
            # files with the same name in two folders are two plugins
            name = f"pybotevolver_plugin_{os.path.splitext(os.path.basename(path))[0]}_{zlib.crc32(path.encode()):08x}"
            spec = importlib.util.spec_from_file_location(name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load plugin {entry}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        else:
            if base not in sys.path:
                sys.path.insert(0, base)
            importlib.import_module(entry)
        _plugins_loaded.add(path or entry)
