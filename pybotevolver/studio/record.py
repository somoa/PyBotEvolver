"""Simulates one trial of any experiment and records what the page draws.

The Swarm Lab's :func:`pybotevolver.web.replay.record` knows the Lab's own tasks. This one takes whatever
a notebook has built: any environment, sensors, actuators or controller. The format is the same, plus
``walls``, ``lights``, ``nests``, ``groups`` and ``open`` (there is no wall around the arena).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from ..config import Config
from ..web.replay import LOCK, MAX_FRAMES, OUTPUT_LABELS, _actions, _direction, _ints, _simulator, describe_sensor


def _sensors(sim):
    """[(sensor, function that gives its values)], for the robots of the first world."""
    inputs = getattr(sim.controller, "inputs", None)
    if inputs:
        return [(i.sensor, lambda i=i: i.values()[0]) for i in inputs]
    out = []
    for s in sim.robot.sensors:
        s.enabled = True
        out.append((s, lambda s=s: s.readings[0][:, :s.nn_values]))
    return out


def describe(s) -> Dict[str, Any]:
    """:func:`describe_sensor`, for any sensor: those whose directions the page cannot draw are only listed."""
    try:
        return describe_sensor(s)
    except AttributeError:
        n = int(s.nn_values)
        d = dict(kind=type(s).__name__, name=type(s).__name__, n=n, signed=[0] * n, labels=[str(k + 1) for k in range(n)])
        angles = np.ravel(getattr(s, "angles", []))
        if len(angles) == n:
            d["facing"] = [float(a) for a in angles]
            d["labels"] = [_direction(a) for a in angles]
        return d


def _groups(sim) -> list:
    """The group of every robot: a team of the environment, or a group with its own controller."""
    team = sim.world.robot_team[0]
    if len(np.unique(team)) > 1:
        return (team - team.min()).tolist()
    out = np.zeros(sim.world.num_robots, dtype=int)
    for k, g in enumerate(getattr(sim.controller, "groups", [])):
        out[g.index] = k
    return out.tolist()


def output_labels(output) -> list:
    """Names of the values that a network output takes."""
    known = OUTPUT_LABELS.get(type(getattr(output, "actuator", None)).__name__, [])
    return known if len(known) == output.n else [str(k + 1) for k in range(output.n)]


def record(cfg: Config, genome=None, seed: int = 1, robots: Optional[int] = None, stopped: int = 0,
           blind: int = 0) -> Dict[str, Any]:
    with LOCK:
        sim, ev = _simulator(cfg, genome, [seed], robots, stopped, blind)
        w = sim.world
        flies = w.dims == 3
        sensors = _sensors(sim)
        try:
            actions, act = _actions(sim)
        except AttributeError:               # robots with no wheels, motors or rotors
            actions, act = [], lambda: np.zeros((w.num_robots, 0))
        frames: Dict[str, list] = {k: [] for k in ("pose", "carry", "values", "acts", "hits", "prey", "z", "prey_z", "lights")}
        score = []

        def snap():
            frames["pose"].append(np.concatenate([w.robot_pos[0] * 1000, w.robot_ori[0][:, None] * 100], -1))
            frames["carry"].append(w.carrying[0] >= 0)
            frames["values"].append(np.concatenate([np.zeros((w.num_robots, 0))] + [v() for _, v in sensors], -1) * 100)
            frames["acts"].append(act() * 100)
            frames["hits"].append(w.collided[0].copy())
            score.append(float(np.asarray(ev.fitness(), dtype=float)[0]))
            frames["lights"].append(w.light_pos[0].copy())
            if w.num_prey:
                seen = w.prey_active[0] & (w.prey_carrier[0] < 0)
                frames["prey"].append(np.where(seen[:, None], w.prey_pos[0] * 1000, 99999))
            if flies:
                frames["z"].append(w.robot_z[0] * 1000)
                if w.num_prey:
                    frames["prey_z"].append(w.prey_z[0] * 1000)

        stride = max(1, -(-w.steps // MAX_FRAMES))
        sim.sense()
        snap()
        for t in range(1, w.steps + 1):
            sim.step()
            if t % stride == 0 or t == w.steps:
                snap()

        def flat(key, scale=1):
            return _ints(np.nan_to_num(np.stack(frames[key])), scale) if frames[key] else []

        out = dict(frames=len(score), seconds=w.steps * w.dt, steps=w.steps, robots=w.num_robots, radius=w.robot_radius,
                   controllers=1, groups=_groups(sim), seed=seed, food=float(w.prey_radius), prey=w.num_prey, watch=None,
                   sensors=[describe(s) for s, _ in sensors], actions=actions,
                   pose=flat("pose"), prey_pos=flat("prey"), carry=flat("carry"), values=flat("values"),
                   acts=flat("acts"), hits=flat("hits"), score=[round(x, 4) if np.isfinite(x) else 0 for x in score],
                   lights=[[float(x), float(y), float(r)] for (x, y), r in zip(w.light_pos[0], w.light_radius[0])],
                   nests=[[float(x), float(y), float(z), float(r)]
                          for (x, y), z, r in zip(w.nest_pos[0], w.nest_z[0], w.nest_radius[0])],
                   walls=[[float(v) for v in b] for b, on in zip(w.walls[0], w.wall_active[0]) if on])
        if np.ptp(np.stack(frames["lights"]), axis=0).max(initial=0) > 1e-3:        # they move
            out["light_pos"] = flat("lights", 1000)
        if sim.failures:
            for key, times in (("stops", sim.failures.break_time), ("blinds", sim.failures.blind_time)):
                out[key] = [round(t * w.dt, 2) if t <= w.steps else None for t in times[0].tolist()]
        if flies:
            out.update(ceiling=float(w.ceiling), balls=np.round(w.obstacles[0][w.obstacle_active[0]], 3).tolist(),
                       z=flat("z"), prey_z=flat("prey_z"), size=2 * w.boundary, open=False)
        else:
            enclosed = bool(sim.environment.args.bool("arena"))
            reach = 2.1 * max(np.abs(np.stack(frames["pose"])[..., :2]).max() / 1000, 0.1)
            out.update(size=max(float(w.width), float(w.height), 0 if enclosed else reach), open=not enclosed)
        return out
