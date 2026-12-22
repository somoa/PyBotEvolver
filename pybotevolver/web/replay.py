"""Runs a controller and records what the page draws, or scores it on new layouts."""
from __future__ import annotations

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

SENSOR_NAMES = {"LightTypeSensor": "Light", "RobotSensor": "Robots", "WallRaySensor": "Walls", "NestSensor": "Nest",
                "PreySensor": "Food", "PreyCarriedSensor": "Carrying"}


def checkpoint_config(folder: str, setup: Dict[str, Any], checkpoint: int):
    """(config, genome) of the controller a run had at ``checkpoint``."""
    cfg = load_config(os.path.join(folder, "_arguments.conf"))
    if setup["method"] == "evolution":
        from ..evolution.population import Population
        path = os.path.join(folder, "populations", f"population{int(checkpoint)}.npz")
        if not os.path.exists(path):
            raise LookupError("That generation is not available")
        return cfg, Population.load(path).best_genome
    from ..rl.train import set_group_policy
    for g in group_names(setup):
        rel = os.path.join("policies", "checkpoints", f"{g}_{int(checkpoint)}.pt")
        if not os.path.exists(os.path.join(folder, rel)):
            raise LookupError("That checkpoint is not available")
        set_group_policy(cfg, g, Args(f"classname=TorchPolicy,file={rel}"))
    return cfg, None


def group_names(setup: Dict[str, Any]):
    return ["a", "b"] if setup["shared"]["controllers"] == 2 else ["all"]


def untrained(setup: Dict[str, Any]):
    """(config, genome) of a random network for ``setup``, to preview a task before training."""
    cfg = build_config(dict(setup, method="evolution", training=dict(network="ctrnn", hidden=5, selection="best",
                                                                     population=10, generations=1, samples=1,
                                                                     mutation=0.1)))
    from ..experiment import make_simulator
    n = make_simulator(cfg, steps=1).genome_length
    return cfg, np.random.default_rng(setup["shared"]["seed"]).standard_normal(n) * 2


def _simulator(cfg: Config, genome, seeds, robots: Optional[int]):
    from ..evolution.evaluation import create_evaluation
    from ..experiment import make_simulator
    if robots:
        cfg = cfg.copy()
        cfg["--robots"].set("numberofrobots", int(robots))
    sim = make_simulator(cfg, seeds=seeds, genome=genome, noise_seed=int(seeds[0]) % 2 ** 31)
    ev = create_evaluation(sim, cfg["--evaluation"])
    sim.add_callback(ev)
    return sim, ev


def _ints(a: np.ndarray, scale: float) -> list:
    return np.rint(np.asarray(a, dtype=float) * scale).astype(int).ravel().tolist()


def record(cfg: Config, genome, seed: int, setup: Dict[str, Any], robots: Optional[int] = None) -> Dict[str, Any]:
    """Simulate one trial. Positions are in millimetres, angles in hundredths of a radian and
    sensor values in hundredths, each flattened frame after frame."""
    with LOCK:
        sim, ev = _simulator(cfg, genome, [seed], robots)
        w = sim.world
        stride = max(1, -(-w.steps // MAX_FRAMES))
        pose, prey, carry, values, wheels, score, hits = [], [], [], [], [], [], []
        ctrl = sim.controller

        def snap():
            pose.append(np.concatenate([w.robot_pos[0] * 1000, w.robot_ori[0][:, None] * 100], -1))
            carry.append((w.carrying[0] >= 0).astype(int))
            values.append(np.concatenate([i.values()[0] for i in ctrl.inputs], -1) * 100)
            wheels.append(w.wheel[0] * 1000)
            hits.append(w.collided[0].astype(int))
            score.append(float(np.asarray(ev.get_fitness())[0]))
            if w.P:
                prey.append(np.where((w.prey_active[0] & (w.prey_carrier[0] < 0))[:, None], w.prey_pos[0] * 1000, 99999))

        sim.sense()
        snap()
        for t in range(1, w.steps + 1):
            sim.step()
            if t % stride == 0 or t == w.steps:
                snap()
        sensors = []
        for s in sim.robot.sensors:
            d = dict(name=SENSOR_NAMES.get(type(s).__name__, type(s).__name__), n=int(s.nn_values))
            if hasattr(s, "angles"):
                d.update(angles=[round(float(a), 4) for a in s.angles], opening=round(float(s.opening[0]), 4),
                         range=float(s.range[0]))
            sensors.append(d)
        return dict(
            frames=len(pose), seconds=w.steps * w.dt, robots=w.N, radius=w.robot_radius, size=w.width,
            speed=setup["world"]["speed"], controllers=setup["shared"]["controllers"],
            nest=float(w.nest_radius[0, 0]) if w.nest_pos.shape[1] else None,
            light=dict(x=float(w.light_pos[0, 0, 0]), y=float(w.light_pos[0, 0, 1]), r=float(w.light_radius[0, 0]))
            if w.light_pos.shape[1] else None,
            watch=setup["world"].get("radius") if setup["task"] == "spread" else None,
            sensors=sensors, prey=w.P, seed=seed, score_name=task(setup["task"])["score"],
            pose=_ints(np.stack(pose), 1), prey_pos=_ints(np.stack(prey), 1) if w.P else [], carry=_ints(np.stack(carry), 1),
            values=_ints(np.stack(values), 1), wheels=_ints(np.stack(wheels), 1), hits=_ints(np.stack(hits), 1),
            score=[round(x, 4) for x in score])


def test(cfg: Config, genome, robots: Optional[int] = None) -> Dict[str, Any]:
    """Score on the same ``TEST_LAYOUTS`` layouts for every run, none of them used in training."""
    seeds = np.random.default_rng(987654321).integers(0, 2 ** 62, size=TEST_LAYOUTS)
    with LOCK:
        sim, ev = _simulator(cfg, genome, seeds, robots)
        sim.run()
        f = np.asarray(ev.get_fitness(), dtype=float)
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
