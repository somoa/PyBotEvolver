"""``pybotevolver export``: turns a trained controller into a program for a real robot."""
from __future__ import annotations

import os
import pprint
import re
import warnings
from typing import Dict, List, Optional

import numpy as np

from ..config import Config
from . import aseba, ccode, epuck2_driver, thymio2_driver
from .runtime import Network

FORMATS = {"thymio2": ("aseba", "python"), "epuck2": ("python", "c")}
NAMES = {"thymio2": "Thymio II", "epuck2": "e-puck2"}


class ExportError(ValueError):
    """The controller cannot run on the real robot; the message says why."""


# ------------------------------------------------------------------------------------- what to export
def _robot_kind(robot) -> str:
    from ..sim.epuck import EPuck2Robot
    from ..sim.thymio import Thymio2Robot
    for cls, kind in ((Thymio2Robot, "thymio2"), (EPuck2Robot, "epuck2")):
        if isinstance(robot, cls):
            return kind
    raise ExportError(f"Only Thymio2Robot and EPuck2Robot controllers can be exported, not {type(robot).__name__}")


def _sensors(kind: str, inputs) -> List[Dict]:
    from ..sim import epuck, thymio
    devices = {"thymio2": {thymio.ThymioProximitySensor: "infrared", thymio.ThymioGroundSensor: "ground"},
               "epuck2": {epuck.EPuckProximitySensor: "infrared", epuck.EPuckDistanceSensor: "distance",
                          epuck.EPuckLightSensor: "light"}}[kind]
    out = []
    for i in inputs:
        device = devices.get(type(i.sensor))
        if device is None:
            raise ExportError(f"A real {NAMES[kind]} has no {type(i.sensor).__name__}. Train with its own sensors: "
                              f"{', '.join(c.__name__ for c in devices)}")
        d = dict(device=device, values=i.n)
        if device in ("infrared", "distance"):
            d["range"] = float(i.sensor.range[0])
        out.append(d)
    return out


def _actuators(kind: str, outputs) -> List[Dict]:
    from ..sim.actuators import RobotRGBColorActuator, TwoWheelActuator
    out = []
    for o in outputs:
        a = getattr(o, "actuator", None)
        if type(a) is TwoWheelActuator:
            out.append(dict(device="wheels", speed=float(a.max_speed)))
        elif type(a) is RobotRGBColorActuator:
            out.append(dict(device="colour", channels=list(o.channels)))
        else:
            raise ExportError(f"A real {NAMES[kind]} has nothing like {type(a or o).__name__}. It can use "
                              f"TwoWheelActuator and RobotRGBColorActuator")
    top = {"thymio2": thymio2_driver.MAX_UNITS / thymio2_driver.UNITS_PER_METRE,
           "epuck2": epuck2_driver.MAX_STEPS / epuck2_driver.STEPS_PER_METRE}[kind]
    for d in out:
        if d.get("speed", 0) > top * 1.001:
            warnings.warn(f"The controller was trained at up to {d['speed']:.3f} m/s, but a real {NAMES[kind]} reaches "
                          f"{top:.3f} m/s. Train with max_speed={top:.3f} in TwoWheelActuator for a closer match.",
                          stacklevel=3)
    return out


def _policy(controller, group: Optional[str]):
    """The object that turns inputs into outputs: ``spec()`` describes it and ``run`` calls it."""
    groups = getattr(controller, "groups", None)
    if groups is None:
        if not hasattr(controller, "network"):
            raise ExportError(f"{type(controller).__name__} has no trained network to export")
        n = controller.world.num_robots
        return controller.network, lambda x: controller.network.propagate(np.repeat(x[None, None], n, 1))[0, 0], None
    names = [g.name for g in groups]
    if group is None and len(groups) > 1:
        raise ExportError(f"The robots have different controllers. Choose one with --group: {', '.join(names)}")
    if group is not None and group not in names:
        raise ExportError(f"No group {group!r}. Groups: {', '.join(names)}")
    g = groups[names.index(group)] if group else groups[0]
    if not g.policy.ready:
        raise ExportError(f"Group {g.name!r} has not been trained")
    return g.policy, lambda x: g.policy.act(np.repeat(x[None, None], g.size, 1))[0, 0], g.name


def describe(config: Config, genome: Optional[np.ndarray] = None, group: Optional[str] = None) -> Dict:
    """Everything a robot needs to run the controller, as plain numbers: its ``sensors`` and
    ``actuators`` in network order, the control step ``dt`` in seconds, and the ``network``.

    The description is checked against the simulator's own network before it is returned."""
    from ..experiment import best_genome, make_simulator
    sim = make_simulator(config, steps=1)
    kind = _robot_kind(sim.robot)
    c = sim.controller
    if c.evolvable:
        if genome is None:
            genome = best_genome(config)
        if genome is None and config["--controllers"].floats("weights") is None:
            raise ExportError("No trained controller found. Give the output folder of an evolution or of train-rl")
        if genome is not None:
            sim.set_genomes(np.asarray(genome, dtype=float))
    policy, run, name = _policy(c, group)
    robot = dict(robot=kind, dt=float(sim.world.dt), sensors=_sensors(kind, c.inputs),
                 actuators=_actuators(kind, c.outputs))
    if hasattr(policy, "network"):
        policy.network.java_math = False
    elif hasattr(policy, "java_math"):
        policy.java_math = False
    if getattr(policy, "deterministic", True) is False:
        policy.deterministic = True  # a robot should not explore
    try:
        robot["network"] = policy.spec()
    except NotImplementedError as e:
        raise ExportError(str(e)) from None
    if name and len(c.groups) > 1:
        robot["group"] = name
    _check(robot, policy, run)
    return robot


def _check(robot: Dict, policy, run) -> None:
    net, rng = Network(robot["network"]), np.random.default_rng(0)
    policy.reset()
    n = sum(s["values"] for s in robot["sensors"])
    for x in rng.random((50, n)) * (rng.random((50, n)) < 0.5):
        if np.abs(np.array(net.step(x.tolist())) - run(x)).max() > 1e-4:
            raise ExportError("The exported network does not behave like the simulated one. Please report this")


def fixed_point_error(robot: Dict, steps: int = 1000, seed: int = 0) -> float:
    """Largest difference between the outputs of the network and of its 16-bit version for the
    Thymio, over random inputs that change slowly as on a moving robot."""
    exact, whole = Network(robot["network"]), aseba.FixedPoint(robot["network"])
    rng, n = np.random.default_rng(seed), sum(s["values"] for s in robot["sensors"])
    x, worst = np.zeros(n), 0.0
    for _ in range(steps):
        new = rng.random(n) * (rng.random(n) < 0.5)
        x = np.where(rng.random(n) < 0.1, new, x)
        ints = np.rint(x * aseba.ONE).astype(int).tolist()
        a, b = exact.step([i / aseba.ONE for i in ints]), whole.step(ints)
        worst = max(worst, max(abs(p - q / aseba.ONE) for p, q in zip(a, b)))
    return worst


# ------------------------------------------------------------------------------------- writing files
def _module_text(module) -> str:
    """A module's source without its imports from this package."""
    with open(module.__file__, encoding="utf-8") as f:
        text = f.read()
    return re.sub(r"^from \.\w+ import .*\n", "", text, flags=re.M)


def python_program(robot: Dict, title: str) -> str:
    """One Python file that runs the controller on a computer and drives the robot."""
    from . import runtime
    driver = thymio2_driver if robot["robot"] == "thymio2" else epuck2_driver
    parts = [_module_text(runtime), _module_text(driver)]
    needs = "tdmclient (or pyserial, to use --usb)" if robot["robot"] == "thymio2" else "pyserial"
    imports, bodies = set(), []
    for text in parts:
        text = re.sub(r'\A""".*?"""\n', "", text, flags=re.S)
        imports |= set(re.findall(r"^import .*$", text, flags=re.M))
        bodies.append(re.sub(r"^import .*\n", "", text, flags=re.M).strip("\n"))
    return "\n".join([f'"""{title}\n\nNeeds: pip install {needs}\nRun with --help to see the options.\n"""',
                      *sorted(imports), "", "", *("\n\n\n".join(bodies)).splitlines(), "", "",
                      "# the trained controller", f"ROBOT = {pprint.pformat(robot, width=118, compact=True, sort_dicts=False)}",
                      "", 'if __name__ == "__main__":', "    main(ROBOT)", ""])


def export_controller(config: Config, genome: Optional[np.ndarray] = None, format: Optional[str] = None,
                      output: Optional[str] = None, group: Optional[str] = None) -> List[str]:
    """Write the controller as a program for the real robot and return the files written.

    ``format``: ``aseba`` (runs on the Thymio II itself), ``c`` (runs on the e-puck2 itself) or
    ``python`` (runs on a computer that drives the robot). By default a Thymio II gets ``aseba`` when the
    network fits, and ``python`` is used otherwise. ``output``: the file, or the folder for ``c``."""
    robot = describe(config, genome, group)
    kind = robot["robot"]
    if format is not None and format not in FORMATS[kind]:
        raise ExportError(f"A {NAMES[kind]} controller can be exported as {' or '.join(FORMATS[kind])}, not {format}")
    source = os.path.basename(os.path.dirname(os.path.abspath(config.source))) if config.source else "an experiment"
    title = (f"{NAMES[kind]} controller trained in PyBotEvolver ({source}"
             f"{', group ' + robot['group'] if 'group' in robot else ''}).")
    program = None
    if kind == "thymio2" and format in (None, "aseba"):
        try:
            program = aseba.program(robot, title)
            error = fixed_point_error(robot)
            if error > 0.1:
                raise aseba.CannotFit(f"the Thymio's whole numbers are too coarse for this network (error {error:.2f})")
            format = "aseba"
        except (aseba.CannotFit, OverflowError) as e:
            if format == "aseba":
                raise ExportError(f"Cannot run on the Thymio itself: {e}. Try --format python") from None
            warnings.warn(f"Writing a program that drives the Thymio from a computer, because it cannot run on the "
                          f"robot itself: {e}", stacklevel=2)
    format = format or "python"
    base = f"{kind}_controller" + (f"_{robot['group']}" if "group" in robot else "")
    if format == "c":
        folder = output or base
        n_out = sum(2 if a["device"] == "wheels" else len(a["channels"]) for a in robot["actuators"])
        files = ccode.network(robot["network"], sum(s["values"] for s in robot["sensors"]), n_out, title)
        files.update({"main.c": ccode.epuck2_main(robot, title), "Makefile": ccode.MAKEFILE})
        texts = {os.path.join(folder, k): v for k, v in files.items()}
    elif format == "aseba":
        texts = {output or base + ".aesl": aseba.aesl(program)}
    else:
        texts = {output or base + ".py": python_program(robot, title)}
    for path, text in texts.items():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    return list(texts)
