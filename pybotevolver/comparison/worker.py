"""One run of a comparison: ``python -m pybotevolver.comparison.worker FOLDER``.

Trains as ``job.json`` says, tests the controller at several moments of the training, always on the same
layouts, and writes ``result.json``.
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from typing import List, Tuple

import numpy as np

from ..config import Args, Config, parse_conf_string
from .results import write_json


def layouts(test_seed: int, samples: int) -> np.ndarray:
    """World seeds of the test. The second number keeps them apart from those of any training."""
    return np.random.default_rng([test_seed, 0x7E57]).integers(0, 2 ** 62, size=samples)


def _in(folder: str) -> Args:
    out = Args()
    out.raw = folder        # set like this, the path can have spaces
    return out


def pick(xs: List[int], points: int) -> List[int]:
    """The positions in ``xs`` (growing) to test: the first, and the closest to each of ``points`` equal steps."""
    goals = np.arange(1, points + 1) / points * xs[-1]
    return sorted({0} | {int(np.argmin(np.abs(np.asarray(xs) - g))) for g in goals})


def train_evolution(cfg: Config, test: Config, job: dict, seeds) -> Tuple[List[int], np.ndarray, float]:
    from ..evolution.evolution import create_evolution
    from ..evolution.executor import SequentialTaskExecutor
    from ..experiment import make_simulator
    evo = create_evolution(cfg, executor=SequentialTaskExecutor(), quiet=True)
    robots = make_simulator(cfg, steps=1).world.num_robots
    xs: List[int] = []
    genomes: List[np.ndarray] = []

    def on_generation(pop):
        steps = pop.steps_per_sample(evo.env_steps)
        x = len(pop.genomes) * pop.episodes_per_genome() * steps * robots
        xs.append(x + (xs[-1] if xs else 0))
        genomes.append(pop.best_genome.copy())

    start = time.time()
    evo.run(on_generation)
    seconds = time.time() - start
    keep = pick(xs, job["points"])
    # one at a time, so that all of them, and those of other methods, face the same random noise
    scores = [SequentialTaskExecutor().evaluate(test, genomes[k][None], seeds, noise_seed=job["test_seed"])[0] for k in keep]
    return [xs[k] for k in keep], np.array(scores), seconds


def train_rl(cfg: Config, test: Config, job: dict, seeds, folder: str) -> Tuple[List[int], np.ndarray, float]:
    import torch
    from ..evolution.executor import SequentialTaskExecutor
    from ..controllers.policies import move_policy_files
    from ..rl.core import rl_config
    from ..rl.train import set_group_policy, train_rl as train
    torch.set_num_threads(1)     # the networks are too small for more threads to help
    planned = job["planned"]
    # the steps in the names of the checkpoints are those of one model; alternating has one for each group
    alternating = (cfg["--rl"].str("trainer", "auto") or "auto").lower() == "alternating"
    groups_learning = _learning(cfg) if alternating else 1
    cfg["--rl"].set("checkpoint", max(1, planned // job["points"] // groups_learning))
    start = time.time()
    res = train(cfg, output=folder, seed=job["seed"], quiet=True)
    seconds = time.time() - start
    models = list(res["trainer"].values()) if isinstance(res["trainer"], dict) else [res["trainer"]]
    total = sum(int(m.num_timesteps) for m in models)

    found = {}                   # the checkpoints of every group, in order
    for g, path in res["policies"].items():
        ext = os.path.splitext(path)[1]
        files = glob.glob(os.path.join(glob.escape(os.path.join(folder, "policies", "checkpoints")), f"{glob.escape(g)}_*{ext}"))
        steps = [(int(m.group(1)), f) for f in files for m in [re.fullmatch(re.escape(g) + r"_(\d+)\.\w+", os.path.basename(f))] if m]
        found[g] = sorted(steps)
    xs, moments = [], []
    for k in range(min(len(v) for v in found.values())):
        x = found[next(iter(found))][k][0] * groups_learning
        if x < total * (1 - 0.5 / job["points"]):          # later ones are nearly the final controller
            xs.append(x)
            moments.append({g: v[k][1] for g, v in found.items()})
    xs.append(total)
    moments.append(res["policies"])
    keep = pick(xs, job["points"])

    kind = {".zip": f"SB3Policy,algorithm={cfg['--rl'].str('algorithm', 'PPO')}", ".pt": "TorchPolicy"}
    test = rl_config(test)
    move_policy_files(test, folder)
    test.source = os.path.join(folder, "_policy.conf")     # policy files are named from here
    scores = []
    for k in keep:
        for g, path in moments[k].items():
            file = os.path.relpath(path, folder).replace(os.sep, "/")
            set_group_policy(test, g, Args(f"classname={kind[os.path.splitext(path)[1]]},file={file}"))
        scores.append(SequentialTaskExecutor().evaluate(test, np.zeros((1, 0)), seeds, noise_seed=job["test_seed"])[0])
    return [xs[k] for k in keep], np.array(scores), seconds


def _learning(cfg: Config) -> int:
    from ..rl.core import RobotSimulation
    learn = cfg["--rl"].str("learn")
    return len(RobotSimulation(cfg, num_envs=1, learn=[x for x in learn.split(";") if x] if learn else None).learn)


def main(folder: str) -> None:
    folder = os.path.abspath(folder)
    with open(os.path.join(folder, "job.json")) as f:
        job = json.load(f)
    cfg, test = (parse_conf_string(job[k], source=job["source"]) for k in ("conf", "test_conf"))
    cfg["--output"] = _in(folder)
    cfg["--random-seed"] = str(job["seed"])
    seeds = layouts(job["test_seed"], job["samples"])
    if job["kind"] == "rl":
        xs, scores, seconds = train_rl(cfg, test, job, seeds, folder)
    else:
        xs, scores, seconds = train_evolution(cfg, test, job, seeds)
    write_json(os.path.join(folder, "result.json"), dict(
        experience=[int(x) for x in xs], scores=np.asarray(scores).tolist(), seconds=round(seconds, 2)))


if __name__ == "__main__":
    main(sys.argv[1])
