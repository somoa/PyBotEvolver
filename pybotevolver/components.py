"""Experiments written in Python::

    import pybotevolver as pb

    experiment = pb.Experiment(
        robot=pb.Thymio2(num_robots=6, sensors=[pb.ThymioProximity(), pb.RobotSensor(range=1, num_sensors=4)]),
        environment=pb.Scattered(width=2, height=2, steps=300),
        evaluation=pb.Aggregation(distance=1),
        population=pb.CMAES(generations=30),
    )
    result = pb.train(experiment)

Every component that an experiment file can name is in ``pybotevolver`` under its class name. The ending
(``Robot``, ``Sensor``, ``Actuator``, ``Environment``, ``EvaluationFunction``, ``Population``, ``Controller``)
can be left out where that leaves no doubt. Settings are keyword arguments, and one that does not exist is an error.
"""
from __future__ import annotations

import ast
import difflib
import inspect
import os
import sys
import textwrap
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .config import Args, Config, canonical_key
from .registry import _REGISTRIES, _ensure_loaded, available

#: the kinds of component that can be made in Python, and the ending of their names
ENDINGS = dict(robot="Robot", sensor="Sensor", actuator="Actuator", environment="Environment", evaluation="EvaluationFunction",
               population="Population", network="", controller="Controller", behaviour="")
_READERS = {"str", "float", "int", "bool", "floats", "sub", "get", "flag_is_false"}


# ------------------------------------------------------------------------------- which settings a class has
def _is_args(node: ast.AST) -> bool:
    """``args`` or ``self.args``."""
    return (isinstance(node, ast.Name) and node.id == "args") or (
        isinstance(node, ast.Attribute) and node.attr == "args" and isinstance(node.value, ast.Name) and node.value.id == "self")


def _read_by(thing, seen: set) -> Dict[str, Any]:
    """{setting: default} that the source of a class or function reads from its ``args``, and that of the
    functions it hands them to."""
    if thing in seen or getattr(thing, "__module__", "builtins") == "builtins":
        return {}
    seen.add(thing)
    found: Dict[str, Any] = {}
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(thing)))):
        if isinstance(node, ast.Compare) and isinstance(node.left, ast.Constant) and _is_args(node.comparators[0]):
            found.setdefault(canonical_key(str(node.left.value)), None)          # "size" in args
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr in _READERS and _is_args(f.value) and node.args \
                and isinstance(node.args[0], ast.Constant):
            key = canonical_key(str(node.args[0].value))
            default = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
            if found.get(key) is None:
                found[key] = default
        elif isinstance(f, ast.Name) and any(_is_args(a) for a in node.args):
            helper = getattr(sys.modules.get(thing.__module__), f.id, None)
            if inspect.isfunction(helper):
                found = {**_read_by(helper, seen), **found}
    return found


@lru_cache(maxsize=None)
def settings_of(cls: type) -> Optional[Dict[str, Any]]:
    """{setting: default} of a component. None if its source cannot be read, as for a class typed at a prompt."""
    found: Dict[str, Any] = {}
    seen: set = set()
    for base in cls.__mro__:
        if base is not object:
            try:
                found = {**_read_by(base, seen), **found}
            except (OSError, TypeError, SyntaxError):
                return None
    return {k: v for k, v in found.items() if k not in ("classname", "id", "load", "genome_length")}


def check_settings(who: str, settings: Iterable[str], known: Optional[Mapping[str, Any]]) -> None:
    """Raise a TypeError for a setting that ``who`` does not have."""
    for name in settings if known is not None else ():
        if name.rstrip("_") not in known:
            close = difflib.get_close_matches(name, known, 1, 0.6)
            raise TypeError(f"{who} has no setting {name!r}. " + (f"Did you mean {close[0]!r}?" if close else
                                                                 f"It has: {', '.join(sorted(known)) or 'none'}"))


# ------------------------------------------------------------------------------- components
class Component:
    """A part of an experiment: its class, and the settings that are not the default."""

    def __init__(self, kind: str, cls: type, settings: Dict[str, Any]):
        self.kind, self.cls, self.settings = kind, cls, settings

    def to_args(self, **more) -> Args:
        args = Args({"classname": self.cls.__name__, **more})
        for k, v in self.settings.items():
            if v is not None:
                args.set(k.rstrip("_"), _plain(k, v))        # lambda_=5, because lambda is a word of Python
        return args

    def __repr__(self):
        return f"{self.cls.__name__}({', '.join(f'{k}={v!r}' for k, v in self.settings.items())})"


def _plain(key: str, value: Any) -> Any:
    """A setting as :class:`Args` understands it."""
    if isinstance(value, (Component, ComponentType)):
        return _component(value).to_args()
    if isinstance(value, Mapping):
        return {k: _plain(k, v) for k, v in value.items()}
    if key in ("sensors", "actuators"):
        return _numbered(key[:-1], value)
    if key in ("features", "bins") and isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return value


def _numbered(kind: str, parts: Sequence) -> Args:
    """Sensors or actuators with the ids 1, 2, 3..."""
    out = Args()
    for k, part in enumerate(parts, 1):
        c = _component(part, kind)
        out.set(f"{c.cls.__name__}_{k}", c.to_args(id=k))
    return out


def _component(part: Any, kind: Optional[str] = None) -> Component:
    """A component from one, or from its class (yours, or one of ``pybotevolver``) without settings."""
    if isinstance(part, ComponentType):
        part = part()
    elif isinstance(part, type):
        part = next((Component(k, part, {}) for k in ENDINGS if part in _REGISTRIES.get(k, {}).values()), part)
    if isinstance(part, type):
        raise TypeError(f"Register {part.__name__} first, with @pb.register({kind or 'evaluation'!r}) above the class")
    if not isinstance(part, Component):
        raise TypeError(f"Expected {'a component' if kind is None else f'the component for {kind}'}, such as "
                        f"pb.{_EXAMPLES.get(kind, 'Thymio2(num_robots=5)')}, not {part!r}")
    if kind is not None and part.kind != kind:
        raise TypeError(f"{part.cls.__name__} is made for {part.kind}=, not for {kind}=")
    return part


_EXAMPLES = dict(robot="Thymio2(num_robots=5)", sensor="LightType(range=3)", actuator="TwoWheel()", environment="Scattered(steps=300)",
                 evaluation="Aggregation()", population="CMAES(size=20)", network="CTRNNMultilayer(hidden_nodes=5)",
                 controller="NeuralNetwork()", behaviour='SwarmBehaviour(features=["speed", "spread"])')


class ComponentType:
    """Makes the components of one class: ``pb.Thymio2`` is one of these."""

    def __init__(self, kind: str, cls: type):
        self.kind, self.cls = kind, cls
        self.__name__, self.__doc__ = cls.__name__, cls.__doc__

    @property
    def __signature__(self):
        known = settings_of(self.cls)
        if known is None:
            return inspect.Signature([inspect.Parameter("settings", inspect.Parameter.VAR_KEYWORD)])
        return inspect.Signature([inspect.Parameter(k if k != "lambda" else "lambda_", inspect.Parameter.KEYWORD_ONLY, default=v)
                                  for k, v in sorted(known.items()) if (k if k != "lambda" else "lambda_").isidentifier()])

    def __call__(self, *args, **settings):
        if args:
            raise TypeError(f"{self.__name__} takes its settings by name, such as pb.{_EXAMPLES[self.kind]}")
        if self.kind == "population" and "genome_length" in settings:
            return self._population(**settings)
        check_settings(self.__name__, settings, settings_of(self.cls))
        return Component(self.kind, self.cls, settings)

    def _population(self, genome_length: int, seed: int = 0, **settings):
        """An algorithm to drive yourself, with ``ask`` and ``tell``."""
        from .evolution.population import Population
        if self.cls.prepare is not Population.prepare:
            raise TypeError(f"{self.__name__} has to know the network that it evolves, so it only works with pb.train")
        check_settings(self.__name__, settings, settings_of(self.cls))
        out = self.cls(Component(self.kind, self.cls, settings).to_args(), genome_length)
        out.generation_seed = int(seed)
        return out

    def __repr__(self):
        return f"<{self.kind} {self.__name__}>"


def _names() -> Dict[str, List[Tuple[str, type]]]:
    """{name: [(kind, class)]}, with full and short names."""
    out: Dict[str, List[Tuple[str, type]]] = {}
    for kind, ending in ENDINGS.items():
        for name, cls in available(kind).items():
            out.setdefault(name, []).append((kind, cls))
            if ending and name.endswith(ending) and name[:-len(ending)] not in ENDINGS.values():     # no pb.Robot for RobotSensor
                out.setdefault(name[:-len(ending)], []).append((kind, cls))
    return out


def find(name: str) -> Optional[ComponentType]:
    """The component called ``name``, or None."""
    found = _names().get(name, [])
    if len({c for _, c in found}) > 1:
        raise AttributeError(f"{name} could be {' or '.join(c.__name__ for _, c in found)}. Use the whole name")
    return ComponentType(*found[0]) if found else None


def names() -> List[str]:
    """The names that :func:`find` knows."""
    return sorted(n for n, found in _names().items() if len({c for _, c in found}) == 1)


# ------------------------------------------------------------------------------- experiments
class Experiment(Config):
    """An experiment made of components, or of dicts with the settings of an experiment file.

    ``robot`` and ``environment`` are needed to simulate it, ``evaluation`` to score it. Robots with no ``actuators``
    get the motors they have. The controller is a neural network that connects every sensor to every
    actuator: ``network`` changes it, and ``controller`` replaces it. ``population`` is for evolution (``behaviour`` too, if
    the algorithm asks for one) and ``rl``, a dict, for deep reinforcement learning; :func:`pybotevolver.train` does
    whichever is there. ``variation`` and ``failures`` are dicts that make the robots imperfect.
    ``plugins`` lists files with components of yours, which only other programs need."""

    def __init__(self, robot=None, environment=None, evaluation=None, *, network=None, controller=None, population=None,
                 behaviour=None, rl: Optional[Mapping[str, Any]] = None, variation: Union[Mapping[str, Any], float, None] = None,
                 failures: Optional[Mapping[str, Any]] = None, simulator: Optional[Mapping[str, Any]] = None,
                 executor: Union[str, Mapping[str, Any], None] = None, seed: int = 1, output: Optional[str] = None,
                 plugins: Sequence[str] = ()):
        super().__init__()
        _ensure_loaded()
        if robot is None or environment is None:
            raise TypeError("An experiment needs at least a robot and an environment")
        if network is not None and controller is not None:
            raise TypeError("The network goes inside the controller: give one or the other")
        if output is not None:
            self["--output"] = _raw(os.fspath(output))
        self["--random-seed"] = str(int(seed))
        if plugins:
            self["--plugins"] = ",".join([plugins] if isinstance(plugins, str) else plugins)
        if simulator is not None:
            check_settings("simulator", simulator, dict.fromkeys(("time_delta", "java_math")))
            self["--simulator"] = Args(simulator)
        self["--robots"] = self._robot(robot)
        if controller is not None:
            self["--controllers"] = _section("controller", controller)
        else:
            net = Args("classname=CTRNNMultilayer") if network is None else _section("network", network)
            for side in ("inputs", "outputs"):
                if side not in net:
                    net.set(side, "auto")
            self["--controllers"] = Args({"classname": "NeuralNetworkController", "network": net})
        self["--environment"] = _section("environment", environment)
        for name, value in (("evaluation", evaluation), ("behaviour", behaviour), ("population", population)):
            if value is not None:
                self["--" + name] = _section(name, value)
        if rl is not None:
            from .training import RL_SETTINGS
            check_settings("rl", rl, dict.fromkeys(RL_SETTINGS + ("seed",)))
            self["--rl"] = Args({k: _hidden(v) if k == "hidden" else v for k, v in rl.items()})
        if variation is not None:
            self["--variation"] = Args(variation if isinstance(variation, Mapping) else {"level": variation})
        if failures is not None:
            self["--failures"] = Args(failures)
        if executor is not None:
            self["--executor"] = Args(executor if isinstance(executor, Mapping) else {"classname": executor})

    @staticmethod
    def _robot(robot) -> Args:
        args = _section("robot", robot)
        if "actuators" not in args:
            from .registry import lookup
            own = lookup("robot", args.classname() or "DifferentialDriveRobot").motors
            args.set("actuators", _numbered("actuator", [ComponentType("actuator", lookup("actuator", a)) for a in own]))
        return args


def _raw(text: str) -> Args:
    out = Args()
    out.raw = text           # set like this, a path can have spaces
    return out


def _hidden(value: Any) -> Any:
    return ";".join(str(int(v)) for v in value) if isinstance(value, (list, tuple)) else value


def _section(kind: str, value: Any) -> Args:
    return Args({k: _plain(k, v) for k, v in value.items()}) if isinstance(value, Mapping) else _component(value, kind).to_args()
