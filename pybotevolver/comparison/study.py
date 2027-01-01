"""Runs a comparison: every method several times, each run in its own process.

    <output>/
        comparison.json                what is compared, and how
        runs/<method>/<seed>/          one training run, a normal PyBotEvolver output folder, with
            job.json                       what the worker has to do
            result.json                    its test scores, written when the run is complete
            worker.log                     what it printed
        report.html, charts and tables (see report.py)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from ..config import Config, load_config, parse_conf_string
from ..registry import absolute_plugins
from .results import Results, write_json

#: sections that belong to a method. All the others describe the world, which is the same for everybody.
OWN = ("--robots", "--controllers", "--population", "--evolution", "--executor", "--rl", "--behaviour", "--output",
       "--random-seed", "--plugins")
MAX_METHODS = 8   # as many as there are colours that can be told apart


def split_method(text: str) -> Tuple[str, str, str]:
    """``"NAME=FILE --section key=value"`` -> (name, file, the rest). The name and the rest are optional."""
    head, *extra = re.split(r"\s+(?=--)", text.strip(), maxsplit=1)
    name, _, path = head.rpartition("=")
    return name.strip() or os.path.splitext(os.path.basename(path))[0], path.strip(), extra[0] if extra else ""


def test_config(cfg: Config, world: Config) -> Config:
    """``cfg`` with its robots and controllers in the environment, and with the fitness, of ``world``."""
    out = cfg.copy()
    for k in list(out.sections):
        if k not in OWN:
            del out.sections[k]
    for k, v in world.sections.items():
        if k not in OWN:
            out[k] = v.copy()
    out["--random-seed"] = str(world.random_seed)
    plugins = absolute_plugins(cfg)
    plugins += [p for p in absolute_plugins(world) if p not in plugins]
    if plugins:
        out["--plugins"] = ",".join(plugins)
    return out


def _same(a: Config, b: Config, own: bool) -> bool:
    def part(c):
        return {k: v.to_dict() for k, v in c.sections.items() if (k == "--robots" if own else k not in OWN)}
    return part(a) == part(b)


def _same_job(a: dict, b: dict) -> bool:
    """Whether two runs are the same. Settings may have been written with the names of version 0.1."""
    def plain(job):
        return {k: parse_conf_string(v).to_conf() if k in ("conf", "test_conf") else v for k, v in job.items()}
    return plain(a) == plain(b)


def _evolution_plan(cfg: Config) -> Tuple[Callable[[int], int], int]:
    """(experience of generation g, planned generations) of an evolution."""
    from ..config import Args
    from ..evolution.evolution import create_evolution
    from ..experiment import make_simulator
    probe = cfg.copy()
    probe.sections.pop("--output", None)
    probe["--executor"] = Args("classname=SequentialTaskExecutor")
    evo = create_evolution(probe, quiet=True)
    if not evo.genome_length:
        raise ValueError("this experiment has nothing to evolve. To train it with deep RL, give it an --rl section")
    pop, robots = evo.population, make_simulator(probe, steps=1).world.num_robots

    def cost(g):
        pop.generation = g
        return pop.size * pop.episodes_per_genome() * pop.steps_per_sample(evo.env_steps) * robots
    return cost, pop.generations


def _plan(cfg: Config, kind: str) -> int:
    """Robot-steps of training that an experiment asks for."""
    if kind == "rl":
        from ..rl.core import RobotSimulation
        learn = cfg["--rl"].str("learn")
        if not RobotSimulation(cfg, num_envs=1, learn=[x for x in learn.split(";") if x] if learn else None).learn:
            raise ValueError("there is no robot group left to train")
        return int(cfg["--rl"].float("timesteps", 100000))
    cost, generations = _evolution_plan(cfg)
    return sum(cost(g) for g in range(generations))


def _set_experience(cfg: Config, kind: str, experience: int) -> None:
    """Make the training as long as it takes to gather about ``experience`` robot-steps."""
    if kind == "rl":
        cfg["--rl"].set("timesteps", experience)
        return
    cost, _ = _evolution_plan(cfg)
    total, g = 0, 0
    while total + cost(g) / 2 < experience or g == 0:      # up to the closest whole generation
        total += cost(g)
        g += 1
    cfg["--population"].set("generations", g)


def _prepare(methods: Mapping[str, Config], experience: Union[int, str, None]) -> Tuple[List[Dict[str, Any]], List[str]]:
    from ..config import Args
    if not 1 <= len(methods) <= MAX_METHODS:
        raise ValueError(f"A comparison takes from 1 to {MAX_METHODS} methods")
    out, notes, slugs = [], [], set()
    configs = {name: cfg.copy() for name, cfg in methods.items()}
    first = next(iter(configs))
    world = configs[first]
    for name, cfg in configs.items():
        kind = "rl" if "--rl" in cfg else "evolution"
        if kind == "evolution" and "--population" not in cfg:
            cfg["--population"] = Args("classname=MuLambdaPopulation")
        for section in ("--output", "--executor"):       # each run gets its own folder and one core
            cfg.sections.pop(section, None)
        plugins = absolute_plugins(cfg)
        if plugins:
            cfg["--plugins"] = ",".join(plugins)
        try:
            planned = _plan(cfg, kind)
        except Exception as e:
            raise ValueError(f"{name}: {e}") from e
        if not _same(cfg, world, own=False):
            notes.append(f"{name} trains in another environment, or with another fitness, than {first}. All are tested in "
                         f"the environment and with the fitness of {first}.")
        if not _same(cfg, world, own=True):
            notes.append(f"{name} and {first} do not have the same robots, sensors and actuators.")
        slug = base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "method"
        while slug in slugs:
            slug = f"{base}-{len(slugs) + 1}"
        slugs.add(slug)
        out.append(dict(name=name, slug=slug, kind=kind, planned=planned, cfg=cfg))
    if experience is not None:
        goal = max(m["planned"] for m in out) if experience == "same" else int(experience)
        if goal <= 0:
            raise ValueError("The experience must be above 0")
        for m in out:
            _set_experience(m["cfg"], m["kind"], goal)
            m["planned"] = _plan(m["cfg"], m["kind"])
    for m in out:
        cfg = m.pop("cfg")
        m.update(conf=cfg.to_conf(), test_conf=test_config(cfg, world).to_conf(),
                 source=os.path.abspath(cfg.source) if cfg.source else None)
    return out, notes


def _read(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _start(folder: str) -> subprocess.Popen:
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([root] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[k] = "1"
    with open(os.path.join(folder, "worker.log"), "wb") as log:
        return subprocess.Popen([sys.executable, "-m", "pybotevolver.comparison.worker", folder],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log, env=env)


def compare(methods: Mapping[str, Union[Config, str]], output: str, runs: int = 10, experience: Union[int, str, None] = None,
            episodes: int = 100, points: int = 10, seed: int = 1, jobs: int = 0, title: str = "", score_name: str = "",
            quiet: bool = False, on_run: Optional[Callable[[int, int], None]] = None,
            should_stop: Optional[Callable[[], bool]] = None) -> Results:
    """Train every method ``runs`` times, test the results, and write a report in the folder ``output``.

    ``methods`` maps names to experiments: a :class:`Config`, or a file with optional extra settings, as in
    ``"phototaxis.conf --population +size=20"``. An experiment with an ``--rl`` section is trained with deep
    reinforcement learning, any other with evolution. Run k of every method uses the random seed ``seed + k - 1``.

    ``experience``: robot-steps of training for every run. None trains as long as each experiment says, and
    ``"same"`` gives all of them as much as the longest one. ``episodes``: how many new layouts each controller is
    tested on. ``points``: how many times during its training a controller is tested, for the learning curves.
    ``jobs``: runs at the same time (default: one for each core).

    Calling it again with the same ``output`` does only the runs that are missing, so it can be interrupted, and
    given more ``runs`` or more methods. ``on_run(done, total)`` is called after each run. When ``should_stop()``
    becomes true, the unfinished runs are dropped and the report covers the others.
    """
    runs, samples, points = int(runs), int(episodes), int(points)
    if runs < 1 or samples < 1 or points < 1:
        raise ValueError("runs, episodes and points must be at least 1")
    configs = {}
    for name, m in methods.items():
        if isinstance(m, str):
            _, path, extra = split_method(m)
            m = load_config(path, extra or None)
        configs[str(name)] = m
    prepared, notes = _prepare(configs, experience)

    waiting = []
    for k in range(seed, seed + runs):                      # a run of every method, then the next one of each, so that
        for m in prepared:                                  # stopping early leaves about as many of each
            folder = os.path.join(output, "runs", m["slug"], str(k))
            job = {key: m[key] for key in ("kind", "conf", "test_conf", "source", "planned")}
            job.update(seed=k, samples=samples, points=points, test_seed=seed)
            old = _read(os.path.join(folder, "job.json"))
            if old is not None and not _same_job(old, job):
                raise ValueError(f"{output} already holds a comparison in which {m['name']} has other settings. "
                                 "Choose another output folder, or repeat the settings to continue it.")
            if not os.path.exists(os.path.join(folder, "result.json")):
                waiting.append((m, k, folder, job))
    os.makedirs(output, exist_ok=True)
    write_json(os.path.join(output, "comparison.json"), dict(
        title=title, score_name=score_name, methods=prepared, runs=runs, samples=samples, points=points, seed=seed, notes=notes))

    total, start = runs * len(prepared), time.time()
    done = total - len(waiting)
    jobs = min(jobs or os.cpu_count() or 1, max(1, len(waiting)))
    if not quiet:
        print(f"{total} runs: {runs} of each method. {f'{done} are already done. ' if done else ''}"
              f"Training {jobs} at a time.", flush=True)
    active: List[tuple] = []
    try:
        while (waiting or active) and not (should_stop and should_stop()):
            while waiting and len(active) < jobs:
                m, k, folder, job = waiting.pop(0)
                os.makedirs(folder, exist_ok=True)
                write_json(os.path.join(folder, "job.json"), job)
                active.append((m, k, folder, _start(folder)))
            for item in [a for a in active if a[3].poll() is not None]:
                active.remove(item)
                m, k, folder, _ = item
                r = _read(os.path.join(folder, "result.json"))
                if r is None:
                    log = os.path.join(folder, "worker.log")
                    with open(log, errors="replace") as f:
                        last = (f.read().strip().splitlines() or ["the process ended without a message"])[-1]
                    raise RuntimeError(f"{m['name']}, run {k - seed + 1}, failed: {last}\nThe full message is in {log}. "
                                       "The finished runs are kept: compare again to continue.")
                done += 1
                if not quiet:
                    print(f"{done:>4} of {total}  {m['name']}, run {k - seed + 1}: score {np.mean(r['scores'][-1]):.4f}  "
                          f"(trained in {r['seconds']:.0f} s, {time.time() - start:.0f} s so far)", flush=True)
                if on_run:
                    on_run(done, total)
            time.sleep(0.05)
    finally:
        for *_, p in active:
            p.kill()
        for *_, p in active:
            p.wait()
    results = Results(output)
    results.save()
    return results


def load_comparison(folder: str) -> Results:
    """The :class:`Results` of a comparison that has already been run."""
    return Results(folder)
