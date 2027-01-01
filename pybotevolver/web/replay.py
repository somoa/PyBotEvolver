"""Runs a controller and records what the page draws, or scores it on new layouts."""
from __future__ import annotations

import math
import os
import re
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional

import numpy as np

from ..config import Args, Config, load_config
from .tasks import build_config, task

# the compiled kernels share one random generator, so simulations in the server take turns
LOCK = threading.Lock()
TEST_LAYOUTS = 50
MAX_FRAMES = 450

SENSOR_NAMES = {"LightTypeSensor": "Light sensor", "RobotSensor": "Robots sensor", "WallRaySensor": "Walls sensor",
                "NestSensor": "Nest sensor", "PreySensor": "Food sensor", "PreyCarriedSensor": "Load",
                "ThymioProximitySensor": "Infrared sensors", "EPuckProximitySensor": "Infrared sensors",
                "KilobotLightSensor": "Light sensor", "KilobotNeighborSensor": "Closest robot",
                "CrazyflieRangerSensor": "Distance sensors", "CrazyflieVelocitySensor": "Own speed"}
# names of the values of sensors that do not point anywhere, and whether they go below zero
VALUE_LABELS = {"PreyCarriedSensor": (["carrying"], [0]),
                "KilobotLightSensor": (["brightness", "brighter"], [0, 1]),
                "KilobotNeighborSensor": (["closeness", "how many", "message"], [0, 0, 0]),
                "CrazyflieVelocitySensor": (["forward", "left", "up"], [1, 1, 1])}


OUTPUT_LABELS = {"TwoWheelActuator": ["left wheel", "right wheel"], "PreyPickerActuator": ["pick up"],
                 "KilobotMotorActuator": ["left motor", "right motor"], "KilobotMessageActuator": ["message"],
                 "MultirotorActuator": ["forward", "turn left", "climb"]}


def _population(folder: str, checkpoint: int) -> str:
    path = os.path.join(folder, "populations", f"population{int(checkpoint)}.npz")
    if not os.path.exists(path):
        raise LookupError("That generation is not available")
    return path


def behaviour_map(folder: str, setup: Dict[str, Any], checkpoint: int):
    """The best network for each kind of behaviour, among those tested up to ``checkpoint``."""
    from ..experiment import map_from_file
    if setup["method"] != "evolution":
        raise LookupError("Only evolution has a behaviour map")
    try:
        return map_from_file(_population(folder, checkpoint))
    except ValueError:  # trained before there were maps
        raise LookupError("This run has no behaviour map")


def describe_map(m) -> Dict[str, Any]:
    """What the page needs to draw a behaviour map: ``cells`` lists [column, row, score]."""
    return dict(bins=list(m.bins), cells=[[*c, round(float(m.fitness[c]), 5)] for c in m.cells()])


def checkpoint_config(folder: str, setup: Dict[str, Any], checkpoint: int, bmap=None, cell=None):
    """(config, genome) of the controller a run had at ``checkpoint``: the best one, or the one in
    a ``cell`` of its behaviour map ``bmap``."""
    cfg = load_config(os.path.join(folder, "_arguments.conf"))
    if cell is not None:
        return cfg, bmap.genome(cell)
    if setup["method"] == "evolution":
        from ..evolution.population import Population
        path = _population(folder, checkpoint)
        return cfg, Population.load(path).best_genome
    from ..rl.train import set_group_policy
    for g in group_names(setup):
        rel = os.path.join("policies", "checkpoints", f"{g}_{int(checkpoint)}.pt")
        if not os.path.exists(os.path.join(folder, rel)):
            raise LookupError("That checkpoint is not available")
        set_group_policy(cfg, g, Args(f"classname=TorchPolicy,file={rel}"))
    return cfg, None


def networks(cfg: Config, genome, setup: Dict[str, Any]) -> Dict[str, Any]:
    """The evolved networks as neurons [kind, label, x, y] and links [from, to, weight, remembers]."""
    from ..controllers.graph import network_graphs
    from ..experiment import make_simulator
    if genome is None:
        raise LookupError("Only evolution has a network to draw")
    controller = make_simulator(cfg, steps=1).controller
    inputs = []
    for i in controller.inputs:
        s = describe_sensor(i.sensor)
        name = s["name"].replace(" sensors", "").replace(" sensor", "")
        inputs += [name if label == name.lower() else f"{name}, {label}" for label in s["labels"][:i.n]]
    outputs = [label for o in controller.outputs for label in OUTPUT_LABELS[type(o.actuator).__name__][:o.n]]
    try:
        graphs = network_graphs(controller, genome, inputs, outputs)
    except ValueError:                   # a network of fixed shape
        raise LookupError("The shape of this network did not evolve")
    return dict(networks=[dict(name=g.name, hidden=g.hidden, links=[[a, b, round(w, 3), int(r)] for a, b, w, r in g.links],
                               neurons=[[k, label, *np.round(at, 4).tolist()] for (k, label, _), at in zip(g.neurons, g.positions())])
                          for g in graphs])


def group_names(setup: Dict[str, Any]):
    return ["a", "b"] if setup["shared"]["controllers"] == 2 else ["all"]


def untrained(setup: Dict[str, Any]):
    """(config, genome) of a random network for ``setup``, to preview a task before training."""
    cfg = build_config(dict(setup, method="evolution", training=dict(network="ctrnn", hidden=5, selection="best",
                                                                     growth=1, population=10, generations=1, samples=1,
                                                                     mutation=0.1)))
    from ..experiment import make_simulator
    n = make_simulator(cfg, steps=1).genome_length
    return cfg, np.random.default_rng(setup["shared"]["seed"]).standard_normal(n) * 2


def _simulator(cfg: Config, genome, seeds, robots: Optional[int], stopped: int = 0, blind: int = 0):
    """``stopped`` robots break down and ``blind`` ones lose their sensors halfway through the trial."""
    from ..evolution.evaluation import create_evaluation
    from ..experiment import with_failures
    from ..sim.simulator import Simulator
    if stopped or blind:
        cfg = with_failures(cfg, robots=int(stopped), sensors=int(blind), start=0.5)
    if robots:
        cfg = cfg.copy()
        cfg["--robots"].set("num_robots", int(robots))
    sim = Simulator(cfg, seeds, noise_seed=int(seeds[0]) % 2 ** 31)
    if genome is not None and sim.controller.evolvable:
        sim.set_genomes(np.asarray(genome))
    ev = create_evaluation(sim, cfg["--evaluation"])
    sim.add_callback(ev)
    return sim, ev


def _ints(a: np.ndarray, scale: float) -> list:
    return np.rint(np.asarray(a, dtype=float) * scale).astype(int).ravel().tolist()


def _direction(angle: float) -> str:
    degrees = round(math.degrees(angle)) % 360
    side = f"{degrees}\u00b0 left" if degrees < 180 else f"{360 - degrees}\u00b0 right"
    return {0: "front", 90: "left", 180: "back", 270: "right"}.get(degrees, side)


def describe_sensor(s) -> Dict[str, Any]:
    """What the page needs to list and draw a sensor. Each value has a label. ``signed`` values go
    from -1 to 1, the others from 0 to 1. A value that looks somewhere has an entry in ``angles``."""
    kind, n = type(s).__name__, int(s.nn_values)
    labels, signed = VALUE_LABELS.get(kind, ([], []))
    d = dict(kind=kind, name=SENSOR_NAMES.get(kind, kind), n=n, labels=labels[:n], signed=signed[:n])
    if hasattr(s, "DIRECTIONS"):         # laser beams: a line as long as the distance they measure
        d.update(beams=s.DIRECTIONS.astype(int).tolist(), range=float(s.range),
                 labels=["front", "back", "left", "right", "up", "down"])
    elif hasattr(s, "angles"):
        angles, levels = np.asarray(s.angles, dtype=float), [""]
        if s.world.dims == 3:
            angles = s.az3d
            levels = [("below", "level", "above")[int(np.sign(e)) + 1] for e in s.elevations]
            d["elevations"] = np.round(s.elevations, 4).tolist()
        d.update(angles=[round(float(a), 4) for a in angles], opening=round(float(s.opening[0]), 4),
                 range=float(s.range[0]), layers=len(levels),
                 labels=[f"{_direction(a)} {levels[k % len(levels)]}".strip() for k, a in enumerate(angles)])
        if hasattr(s, "PLACES"):         # they sit on the body instead of at its centre
            d["places"] = [[round(float(x), 4) for x in p] for p in s.PLACES]
            behind = [k for k, a in enumerate(angles) if d["labels"][k] == "back"]
            if len(behind) == 2:
                for k in behind:
                    d["labels"][k] = "back left" if s.PLACES[k][1] > 0 else "back right"
    elif kind == "KilobotNeighborSensor":
        d["around"] = float(s.range)
    if not d["signed"]:
        d["signed"] = [0] * n
    if len(d["labels"]) != n:
        d["labels"] = [str(k + 1) for k in range(n)]
    return d


def _actions(sim):
    """(what the page lists, function that reads the values) of what the robots do. Values are shares
    of the largest possible one."""
    from ..sim.kilobot import KilobotMessageActuator, KilobotMotorActuator
    from ..sim.sim3d import MultirotorActuator
    robot, w = sim.robot, sim.world
    flight, motors = robot.actuator_by_type(MultirotorActuator), robot.actuator_by_type(KilobotMotorActuator)
    if flight:
        return ([dict(name="Flight commands", labels=["forward", "turn left", "climb"], signed=[1, 1, 1])],
                lambda: flight.command[0] / flight.scale)
    if motors:
        radio = robot.actuator_by_type(KilobotMessageActuator)
        about = [dict(name="Motors", labels=["left", "right"], signed=[0, 0])]
        if radio:
            about.append(dict(name="Talking", labels=["message"], signed=[0]))
        return about, lambda: np.concatenate([motors.power[0]] + ([radio.outgoing[0]] if radio else []), -1)
    from ..sim.actuators import TwoWheelActuator
    top = robot.actuator_by_type(TwoWheelActuator).max_speed
    return [dict(name="Wheels", labels=["left", "right"], signed=[1, 1])], lambda: w.wheel[0] / top


def record(cfg: Config, genome, seed: int, setup: Dict[str, Any], robots: Optional[int] = None,
           stopped: int = 0, blind: int = 0) -> Dict[str, Any]:
    """Simulate one trial. Positions are in millimetres, angles in hundredths of a radian and
    sensor and action values in hundredths, each flattened frame after frame. Flying robots and
    what floats around them also have heights (``z``). ``stops`` and ``blinds`` list, for every robot, the
    second in which it breaks down or loses its sensors, or None."""
    with LOCK:
        sim, ev = _simulator(cfg, genome, [seed], robots, stopped, blind)
        w = sim.world
        stride = max(1, -(-w.steps // MAX_FRAMES))
        pose, prey, carry, values, acts, score, hits, z, prey_z = [], [], [], [], [], [], [], [], []
        ctrl, flies = sim.controller, w.dims == 3
        actions, act = _actions(sim)

        def snap():
            pose.append(np.concatenate([w.robot_pos[0] * 1000, w.robot_ori[0][:, None] * 100], -1))
            carry.append((w.carrying[0] >= 0).astype(int))
            values.append(np.concatenate([i.values()[0] for i in ctrl.inputs], -1) * 100)
            acts.append(act() * 100)
            hits.append(w.collided[0].astype(int))
            score.append(float(np.asarray(ev.fitness())[0]))
            if w.num_prey:
                prey.append(np.where((w.prey_active[0] & (w.prey_carrier[0] < 0))[:, None], w.prey_pos[0] * 1000, 99999))
            if flies:
                z.append(w.robot_z[0] * 1000)
                if w.num_prey:
                    prey_z.append(w.prey_z[0] * 1000)

        sim.sense()
        snap()
        for t in range(1, w.steps + 1):
            sim.step()
            if t % stride == 0 or t == w.steps:
                snap()
        space = {}
        if flies:
            balls = w.obstacles[0][w.obstacle_active[0]]
            space = dict(ceiling=float(w.ceiling), balls=np.round(balls, 3).tolist(), z=_ints(np.stack(z), 1),
                         prey_z=_ints(np.stack(prey_z), 1) if w.num_prey else [])
        sensors = [describe_sensor(s) for s in sim.robot.sensors]
        for s in sensors:
            if s["kind"] == "NestSensor" and setup["task"] == "cross":
                s["name"] = "Target sensor"
        fails = {}
        if sim.failures:
            fails = {key: [round(t * w.dt, 2) if t <= w.steps else None for t in times[0].tolist()]
                     for key, times in (("stops", sim.failures.break_time), ("blinds", sim.failures.blind_time))}
        nest = None
        if w.nest_pos.shape[1]:
            x, y = w.nest_pos[0, 0]
            nest = dict(x=float(x), y=float(y), z=float(w.nest_z[0, 0]) if flies else 0, r=float(w.nest_radius[0, 0]))
        return dict(
            robot=setup["robot"], frames=len(pose), seconds=w.steps * w.dt, robots=w.num_robots, radius=w.robot_radius,
            size=2 * w.boundary if flies else w.width, controllers=setup["shared"]["controllers"],
            nest=nest, food=float(w.prey_radius), **space, **fails,
            light=dict(x=float(w.light_pos[0, 0, 0]), y=float(w.light_pos[0, 0, 1]), r=float(w.light_radius[0, 0]))
            if w.light_pos.shape[1] else None,
            watch=setup["world"].get("radius") if setup["task"] == "spread" else None,
            sensors=sensors, actions=actions, prey=w.num_prey, seed=seed, score_name=task(setup["task"])["score"],
            pose=_ints(np.stack(pose), 1), prey_pos=_ints(np.stack(prey), 1) if w.num_prey else [], carry=_ints(np.stack(carry), 1),
            values=_ints(np.stack(values), 1), acts=_ints(np.stack(acts), 1), hits=_ints(np.stack(hits), 1),
            score=[round(x, 4) for x in score])


def test(cfg: Config, genome, robots: Optional[int] = None, stopped: int = 0, blind: int = 0) -> Dict[str, Any]:
    """Score on the same ``TEST_LAYOUTS`` layouts for every run, none of them used in training."""
    seeds = np.random.default_rng(987654321).integers(0, 2 ** 62, size=TEST_LAYOUTS)
    with LOCK:
        sim, ev = _simulator(cfg, genome, seeds, robots, stopped, blind)
        sim.run()
        f = np.asarray(ev.fitness(), dtype=float)
    return dict(layouts=len(f), mean=float(f.mean()), sd=float(f.std()), low=float(f.min()), high=float(f.max()),
                scores=[round(x, 4) for x in np.sort(f).tolist()])


class Cache:
    """Keeps the last results of slow calls."""

    def __init__(self, size: int = 48):
        self.size, self.items, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, key, make):
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                return self.items[key]
        value = make()
        with self.lock:
            self.items[key] = value
            while len(self.items) > self.size:
                self.items.popitem(last=False)
        return value


def checkpoints(folder: str) -> list:
    """Sorted numbers of the checkpoints saved in a run folder."""
    out = set()
    for sub in ("populations", os.path.join("policies", "checkpoints")):
        path = os.path.join(folder, sub)
        for f in os.listdir(path) if os.path.isdir(path) else []:
            m = re.search(r"(\d+)\.(npz|pt)$", f)
            if m:
                out.add(int(m.group(1)))
    return sorted(out)
