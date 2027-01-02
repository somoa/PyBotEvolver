"""One way to train, whatever the method: :func:`train` runs evolution or deep reinforcement learning and returns a
:class:`TrainingResult`."""
from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np

from .config import Args, Config, load_config
from .registry import _ensure_loaded

METHODS = ("evolution", "rl")
RL_SETTINGS = ("trainer", "algorithm", "timesteps", "num_envs", "hidden", "activation", "learning_rate", "gamma", "learn",
               "rounds", "checkpoint", "policy", "device", "tensorboard", "sb3", "ppo")


class TrainingResult:
    """What :func:`train` returns, and what its ``callback`` gets while it works.

    * ``experiment``: the experiment with the trained controller. ``best_genome`` goes with it after evolution.
      After reinforcement learning that is None, because the experiment names the files of the trained policies.
    * ``history``: one dict for each generation or episode, with ``iteration``, ``steps`` (taken by all robots so far),
      ``seconds``, ``score``, ``mean``, ``low`` and ``high``. In an evolution, the score is that of the best genome of the
      generation and the mean that of all. In reinforcement learning, both are the mean over the worlds.
    * ``method`` (``"evolution"`` or ``"rl"``), ``state`` (``"training"``, ``"done"`` or ``"stopped"``) and ``seconds``.
    * ``population``: the last population of an evolution. ``model``: the trained Stable-Baselines3 model, a dict of them,
      or the :class:`~pybotevolver.rl.MultiGroupPPO`. ``policies``: the file of every trained group of robots.
    * ``folder``: where the files are, if there are any.
    """

    def __init__(self, experiment: Config, method: str):
        self.experiment, self.method = experiment, method
        self.best_genome: Optional[np.ndarray] = None
        self.best_fitness = float("nan")
        self.history: List[Dict[str, float]] = []
        self.population = None
        self.model = None
        self.policies: Dict[str, str] = {}
        self.folder: Optional[str] = None
        self.state, self.seconds = "training", 0.0
        self._start = time.time()
        self._temporary: Optional[tempfile.TemporaryDirectory] = None     # removed together with the result

    @property
    def score(self) -> float:
        """The last score of :attr:`history`. :meth:`evaluate` gives a fairer one."""
        return self.history[-1]["score"] if self.history else float("nan")

    def _row(self, iteration: int, steps: int, score: float, mean: float, low: float, high: float) -> None:
        self.seconds = time.time() - self._start
        self.history.append(dict(iteration=int(iteration), steps=int(steps), seconds=round(self.seconds, 2),
                                 score=float(score), mean=float(mean), low=float(low), high=float(high)))

    def _trained(self) -> None:
        if self.method == "evolution" and self.best_genome is None:
            raise ValueError("This training was stopped before its first generation ended")

    def evaluate(self, episodes: int = 100, seed: int = 0, workers: int = 0) -> np.ndarray:
        """The fitness of the trained controller in ``episodes`` new trials."""
        from .experiment import evaluate
        self._trained()
        return evaluate(self.experiment, self.best_genome, episodes, seed, workers)

    def save(self, folder: str) -> str:
        """Save everything in ``folder``. ``load_config(folder)`` opens the trained experiment again, and
        ``pybotevolver view FOLDER`` shows it. Returns the folder."""
        self._trained()
        here = self._temporary.name if self._temporary else self.folder
        if here is not None:
            if os.path.abspath(here) != os.path.abspath(folder):
                shutil.copytree(here, folder, dirs_exist_ok=True)
        else:
            from .evolution.storage import DiskStorage
            storage = DiskStorage(folder, self.experiment)
            storage.start()
            storage.save_population(self.population)
        return folder

    def plot(self, ax=None):
        """The learning curve. Returns the Matplotlib axes."""
        import matplotlib.pyplot as plt
        if ax is None:
            ax = plt.subplots(figsize=(6.5, 4))[1]
            ax.spines[["top", "right"]].set_visible(False)
        x = [r["steps"] for r in self.history]
        ax.fill_between(x, [r["low"] for r in self.history], [r["high"] for r in self.history], alpha=0.15, lw=0)
        ax.plot(x, [r["score"] for r in self.history], lw=2, label="best" if self.method == "evolution" else None)
        if self.method == "evolution":
            ax.plot(x, [r["mean"] for r in self.history], lw=1.5, label="average")
            ax.legend(frameon=False)
        ax.set(xlabel="steps taken by all robots in training", ylabel="fitness")
        return ax

    def __repr__(self):
        what = "generations" if self.method == "evolution" else "episodes"
        return f"TrainingResult({self.state}: {len(self.history)} {what} in {self.seconds:.0f} s, score {self.score:.3f})"


def method_of(experiment: Config) -> str:
    """``"rl"`` for an experiment with an ``--rl`` section, otherwise ``"evolution"``."""
    return "rl" if experiment.get("--rl") is not None else "evolution"


def train(experiment: Union[Config, str], *, output: Optional[str] = None, seed: Optional[int] = None,
          callback: Optional[Callable[[TrainingResult], Any]] = None, method: Optional[str] = None,
          quiet: bool = False, **settings) -> TrainingResult:
    """Train the controller of ``experiment`` (or of the file with this name).

    It learns with deep reinforcement learning if the experiment has an ``--rl`` section, and evolves otherwise;
    ``method="evolution"`` or ``"rl"`` decides it here. ``output`` is a folder for the results, ``seed`` replaces
    ``--random-seed``, and ``quiet`` hides the progress. Other ``settings`` change those of ``--population``
    (``generations=20, size=50``) or ``--rl`` (``timesteps=100000, num_envs=32``).

    ``callback`` is called with the :class:`TrainingResult` so far after every generation or episode.
    Training stops, keeping what it has learned, when it returns False."""
    cfg = experiment.copy() if isinstance(experiment, Config) else load_config(experiment)
    method = method or method_of(cfg)
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}, not {method!r}")
    if output is not None:
        out = Args()
        out.raw = os.fspath(output)            # set like this, the path can have spaces
        cfg["--output"] = out
    if seed is not None:
        cfg["--random-seed"] = str(int(seed))
    _change(cfg, method, settings)
    if seed is not None and method == "rl":
        cfg["--rl"].remove("seed")             # it would win over --random-seed
    return run(TrainingResult(cfg, method), callback, quiet)


def _change(cfg: Config, method: str, settings: Dict[str, Any]) -> None:
    from .components import check_settings, settings_of
    from .registry import lookup
    section = "--population" if method == "evolution" else "--rl"
    args = cfg.get(section)
    if args is None:
        args = Args("classname=MuLambdaPopulation") if method == "evolution" else Args()
        cfg[section] = args
    if not settings:
        return
    if method == "evolution":
        _ensure_loaded()
        known = settings_of(lookup("population", args.classname() or "MuLambdaPopulation"))
    else:
        known = dict.fromkeys(RL_SETTINGS)
    check_settings("train", settings, known)
    for k, v in settings.items():
        args.set(k.rstrip("_"), v)


def run(result: TrainingResult, callback: Optional[Callable[[TrainingResult], Any]] = None,
        quiet: bool = True) -> TrainingResult:
    """Do the training that ``result`` describes, and fill it in."""
    _ensure_loaded()
    stop = (_evolve if result.method == "evolution" else _learn)(result, callback or (lambda r: None), quiet)
    result.seconds = time.time() - result._start
    result.state = "stopped" if stop else "done"
    return result


def _evolve(result: TrainingResult, callback, quiet: bool) -> bool:
    from .evolution.evolution import create_evolution
    from .experiment import make_simulator
    cfg = result.experiment
    evo = create_evolution(cfg, quiet=quiet)
    result.population, result.folder = evo.population, cfg.value("--output")
    robots = make_simulator(cfg, steps=1).world.num_robots
    steps, stopped = [0], []

    def on_generation(p):
        steps[0] += len(p.genomes) * p.episodes_per_genome() * p.steps_per_sample(evo.env_steps) * robots
        result.best_genome, result.best_fitness = np.array(p.best_genome), p.best_fitness
        result._row(p.generation, steps[0], p.highest, p.average, p.lowest, p.highest)
        if callback(result) is False:
            stopped.append(True)
            evo.stop()

    result.population = evo.run(on_generation)
    if result.best_genome is None and evo.population.best_genome is not None:      # resumed, with nothing left to do
        result.best_genome, result.best_fitness = evo.population.best_genome, evo.population.best_fitness
    return bool(stopped)


def _learn(result: TrainingResult, callback, quiet: bool) -> bool:
    try:
        from .rl.train import train_rl
    except ImportError as e:
        raise ImportError(f"{e}. Install the reinforcement learning extras: pip install 'pybotevolver[rl]'") from e
    cfg = result.experiment
    result.folder = folder = cfg.value("--output")
    if not folder:
        result._temporary = tempfile.TemporaryDirectory(prefix="pybotevolver-")
        folder = result._temporary.name
    stopped = []

    def on_episode(steps, scores):
        result._row(len(result.history), steps, np.mean(scores), np.mean(scores), np.min(scores), np.max(scores))
        if callback(result) is False:
            stopped.append(True)
            return False

    out = train_rl(cfg, output=folder, quiet=quiet, on_episode=on_episode)
    result.model, result.policies, result.experiment = out["trainer"], out["policies"], load_config(out["config"])
    return bool(stopped)
