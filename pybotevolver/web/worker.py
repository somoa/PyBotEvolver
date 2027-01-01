"""Trains one run of the web app: ``python -m pybotevolver.web.worker FOLDER``.

The folder holds ``setup.json``. The worker writes ``progress.jsonl`` (one line per
generation or training round, or per finished run of a comparison), the usual PyBotEvolver output files, and ``result.json``
when it ends. It stops early, keeping what it has learned, when a file called ``stop``
appears, when ``--max-minutes`` have passed, or when the server that started it is gone.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

import numpy as np

from .tasks import build_config


def write_json(path: str, data) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


class Progress:
    def __init__(self, folder: str, max_minutes: float):
        self.folder, self.max_seconds = folder, max_minutes * 60
        self.parent = os.getppid()
        self.start = time.time()
        self.file = open(os.path.join(folder, "progress.jsonl"), "a", buffering=1)
        self.reason = None

    def row(self, k: int, experience: int, score: float, low: float, high: float) -> None:
        self.file.write(json.dumps(dict(k=k, x=int(experience), t=round(time.time() - self.start, 2),
                                        score=round(score, 5), low=round(low, 5), high=round(high, 5))) + "\n")

    def should_stop(self) -> bool:
        if os.path.exists(os.path.join(self.folder, "stop")):
            self.reason = "stopped"
        elif self.max_seconds and time.time() - self.start > self.max_seconds:
            self.reason = "time limit"
        elif os.getppid() != self.parent:
            self.reason = "server stopped"
        return self.reason is not None


def train_evolution(cfg, progress: Progress) -> None:
    from ..evolution.evolution import create_evolution
    evo = create_evolution(cfg, quiet=True)
    robots = cfg["--robots"].int("num_robots")
    per_network = evo.population.episodes * evo.env_steps * robots
    tested = [0]

    def on_generation(pop):
        tested[0] += len(pop.genomes)  # MAP-Elites does not test the same number every time
        progress.row(pop.generation, tested[0] * per_network, pop.highest, pop.average, pop.highest)
        if progress.should_stop():
            evo.stop()

    evo.run(on_generation)


def train_rl(cfg, folder: str, progress: Progress) -> None:
    import torch
    from ..rl import MultiGroupPPO, RobotSimulation
    from ..rl.train import extra_kwargs, set_group_policy
    from ..config import Args
    torch.set_num_threads(1)  # the networks are too small for more threads to help
    rl = cfg["--rl"]
    os.makedirs(os.path.join(folder, "policies", "checkpoints"), exist_ok=True)
    cfg.save(os.path.join(folder, "_arguments.conf"))
    sim = RobotSimulation(cfg, num_envs=rl.int("num_envs"), seed=cfg.random_seed)
    hidden = [int(x) for x in rl.str("hidden").split(";")]
    trainer = MultiGroupPPO(sim, hidden=hidden, learning_rate=rl.float("learning_rate"), gamma=rl.float("gamma"),
                            seed=cfg.random_seed, verbose=0, **extra_kwargs(rl.sub("ppo")))
    count = [0]

    def after_round(t, episodes):
        for e in episodes:
            f = e["fitness"]
            for g in t.groups:  # the policy first, so that a listed checkpoint always exists
                t.save(g, os.path.join(folder, "policies", "checkpoints", f"{g}_{count[0]}.pt"))
            progress.row(count[0], t.num_timesteps, float(np.mean(f)), float(np.min(f)), float(np.max(f)))
            count[0] += 1
        return not progress.should_stop()

    trainer.learn(rl.int("timesteps"), callback=after_round)
    for g in trainer.groups:
        trainer.save(g, os.path.join(folder, "policies", f"{g}.pt"))
        set_group_policy(cfg, g, Args(f"classname=TorchPolicy,file=policies/{g}.pt"))
    cfg.save(os.path.join(folder, "_policy.conf"))  # "pybotevolver view FOLDER" uses it


def train_comparison(setup, folder: str, workers: int, progress: Progress) -> None:
    from ..comparison import compare
    from .tasks import task
    done = [0]

    def on_run(k, total):
        done[0] = k
        progress.row(k, k, 0, 0, 0)

    try:
        compare({m["name"]: build_config(m["setup"]) for m in setup["methods"]}, folder, runs=setup["runs"],
                experience="same" if setup["same"] else None, jobs=workers, title=task(setup["task"])["name"],
                score_name=task(setup["task"])["score"], quiet=True, on_run=on_run, should_stop=progress.should_stop)
    except ValueError:
        if done[0] or not progress.reason:     # otherwise it was stopped before there was anything to report
            raise


def finish(folder: str, progress: Progress, result: dict) -> None:
    write_json(os.path.join(folder, "result.json"), dict(result, seconds=round(time.time() - progress.start, 1)))


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-minutes", type=float, default=0)
    a = p.parse_args(argv)
    folder = os.path.abspath(a.folder)
    progress = Progress(folder, a.max_minutes)
    try:
        with open(os.path.join(folder, "setup.json")) as f:
            setup = json.load(f)
        if setup["method"] == "comparison":
            train_comparison(setup, folder, a.workers, progress)
            return finish(folder, progress, dict(state="stopped" if progress.reason else "done", reason=progress.reason))
        os.chdir(folder)  # and "--output .", because experiment files cannot hold paths with spaces
        cfg = build_config(setup, output=".", workers=a.workers)
        if setup["method"] == "evolution":
            train_evolution(cfg, progress)
        else:
            train_rl(cfg, folder, progress)
        result = dict(state="stopped" if progress.reason else "done", reason=progress.reason)
    except Exception as e:
        traceback.print_exc()
        result = dict(state="failed", reason=f"{type(e).__name__}: {e}")
    finish(folder, progress, result)


if __name__ == "__main__":
    main()
