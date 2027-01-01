"""Experiment folder layout, compatible with JBotEvolver's ``DiskStorage``.

<output>/
    _arguments.conf          configuration used
    _fitness.log             best / average / worst fitness per generation
    _generationnumber        last saved generation
    _restartevolution.conf   resume the evolution
    _showbest_current.conf   replay the best individual of the last generation
    populations/populationN.npz
    show_best/showbestN.conf
"""
from __future__ import annotations

import datetime
import glob
import os
import re
from typing import List, Optional, Tuple

from ..config import Config
from ..registry import absolute_plugins


class DiskStorage:
    def __init__(self, output: str, config: Config):
        self.output = output
        self.config = config.copy()
        plugins = absolute_plugins(config)      # the saved configurations live in another folder
        if plugins:
            self.config["--plugins"] = ",".join(plugins)
        os.makedirs(os.path.join(output, "populations"), exist_ok=True)
        os.makedirs(os.path.join(output, "show_best"), exist_ok=True)
        self.fitness_log = os.path.join(output, "_fitness.log")

    def start(self, resume: bool = False) -> None:
        cfg = self.config.copy()
        pop = cfg.get("--population")
        if pop is not None:
            for k in ("load", "show_best", "parent_folder"):
                pop.remove(k)
        self._save(cfg, os.path.join(self.output, "_arguments.conf"))
        if not resume or not os.path.exists(self.fitness_log):
            with open(self.fitness_log, "w") as f:
                f.write("# Evolution started on " + datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S") + "\n")
                f.write("# Generation\t   Best \t   Average \t   Worst\n")

    def population_path(self, generation: int) -> str:
        return os.path.join(self.output, "populations", f"population{generation}.npz")

    def save_population(self, population) -> None:
        g = population.generation
        population.save(self.population_path(g))
        with open(self.fitness_log, "a") as f:
            f.write(f"\t{g:3d}\t\t{population.highest:8.3f}\t{population.average:8.3f}\t{population.lowest:8.3f}\n")
        with open(os.path.join(self.output, "_generationnumber"), "w") as f:
            f.write(f"{g}\n")
        rel = os.path.join(self.output, "populations", f"population{g}")
        self._write_with_population(os.path.join(self.output, "_restartevolution.conf"), f"load={rel}")
        self._write_with_population(os.path.join(self.output, "_showbest_current.conf"), f"load={rel},show_best")
        self._write_with_population(os.path.join(self.output, "show_best", f"showbest{g}.conf"), f"load={rel},show_best")

    def _write_with_population(self, path: str, value: str) -> None:
        cfg = self.config.copy()
        old = cfg.get("--population")
        new = old.copy() if old is not None else None
        if new is not None:
            for k in ("load", "show_best", "parent_folder"):
                new.remove(k)
            text = new.to_string()
            cfg["--population"] = value + ("," + text if text else "")
        else:
            cfg["--population"] = value
        self._save(cfg, path)

    @staticmethod
    def _save(cfg: Config, path: str) -> None:
        from ..controllers.policies import move_policy_files
        move_policy_files(cfg, os.path.dirname(path))
        cfg.save(path)


def latest_population(folder: str) -> Optional[str]:
    files = population_files(os.path.join(folder, "populations"))
    return files[-1][1] if files else None


def population_files(folder: str) -> List[Tuple[int, str]]:
    """(generation, path) of every population saved in a ``populations`` folder, in order."""
    files = glob.glob(os.path.join(folder, "population*.npz"))
    return sorted((int(re.findall(r"population(\d+)", os.path.basename(p))[0]), p) for p in files)


def resolve_population_path(load: str, config_source: Optional[str]) -> str:
    """Find a population file given the ``load=`` value (relative to cwd or the conf folder)."""
    candidates = [load]
    if config_source:
        base = os.path.dirname(os.path.abspath(config_source))
        candidates += [os.path.join(base, load), os.path.join(base, "populations", os.path.basename(load)),
                       os.path.join(base, "..", "populations", os.path.basename(load))]
    for c in candidates:
        for p in (c, c + ".npz"):
            if os.path.isfile(p):
                return p
    raise FileNotFoundError(f"Population file not found: {load}")
