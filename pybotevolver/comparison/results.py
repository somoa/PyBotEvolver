"""The results of a comparison: tables, statistics and charts from the folder it was run in."""
from __future__ import annotations

import csv
import glob
import itertools
import json
import math
import os
from typing import Any, Dict, List, Sequence

import numpy as np

from . import stats


def write_json(path: str, data) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


class Method:
    """One of the compared methods and its finished runs. The arrays have one row for each run."""

    def __init__(self, info: Dict[str, Any], folder: str, seeds: Sequence[int]):
        self.name, self.kind, self.info = info["name"], info["kind"], info
        self.seeds, self.folders, self.results = [], [], []
        for s in seeds:
            path = os.path.join(folder, "runs", info["slug"], str(s))
            try:
                with open(os.path.join(path, "result.json")) as f:
                    self.results.append(json.load(f))
            except FileNotFoundError:
                continue
            self.seeds.append(s)
            self.folders.append(path)
        #: score of the final controller on every test layout, (runs, layouts)
        self.trials = np.array([r["scores"][-1] for r in self.results], dtype=float).reshape(len(self.results), -1)
        #: score of every run: the average over the layouts
        self.scores = self.trials.mean(axis=1) if self.results else np.zeros(0)
        self.experience = np.array([r["experience"][-1] for r in self.results], dtype=float)
        self.seconds = np.array([r["seconds"] for r in self.results], dtype=float)

    def curve(self, points: int = 50):
        """(experience, scores of every run at that moment), read off straight lines between the tests."""
        lines = [(np.array(r["experience"], dtype=float), np.mean(r["scores"], axis=1)) for r in self.results]
        x = np.linspace(max(a[0] for a, _ in lines), min(a[-1] for a, _ in lines), points)
        return x, np.array([np.interp(x, a, b) for a, b in lines])


class Results:
    """What a comparison found. ``methods`` has a :class:`Method` for each method that has finished runs."""

    def __init__(self, folder: str):
        self.folder = os.path.abspath(folder)
        path = os.path.join(self.folder, "comparison.json")
        if not os.path.exists(path):
            raise FileNotFoundError(f"There is no comparison in {folder}")
        with open(path) as f:
            self.info = json.load(f)
        seeds = range(self.info["seed"], self.info["seed"] + self.info["runs"])
        everybody = [Method(m, self.folder, seeds) for m in self.info["methods"]]
        self.methods: List[Method] = [m for m in everybody if len(m.scores)]
        self.missing = {m.name: len(seeds) - len(m.scores) for m in everybody if len(m.scores) < len(seeds)}
        if not self.methods:
            raise ValueError("No run of this comparison has finished yet")

    @property
    def title(self) -> str:
        return self.info["title"] or " vs ".join(m.name for m in self.methods)

    @property
    def score_name(self) -> str:
        return self.info["score_name"] or "Score"

    def __getitem__(self, name: str) -> Method:
        for m in self.methods:
            if m.name == name:
                return m
        raise KeyError(name)

    def number(self, v: float) -> str:
        """``v`` with as many decimals as suit the scores of this comparison."""
        size = max(abs(float(m.scores.mean())) for m in self.methods)
        digits = 2 if size == 0 else max(0, min(4, 2 - math.floor(math.log10(size))))
        return f"{v:.{digits}f}" if math.isfinite(v) else "n/a"

    # -- statistics --------------------------------------------------------------------------
    def summary(self) -> List[Dict[str, Any]]:
        """For each method, statistics over its runs. ``low`` and ``high`` are the 95% confidence interval of the mean."""
        out = []
        for m in self.methods:
            low, high = stats.mean_interval(m.scores)
            out.append(dict(method=m.name, runs=len(m.scores), mean=float(m.scores.mean()), low=low, high=high,
                            sd=float(m.scores.std(ddof=1)) if len(m.scores) > 1 else math.nan,
                            median=float(np.median(m.scores)), worst=float(m.scores.min()), best=float(m.scores.max()),
                            experience=float(m.experience.mean()), seconds=float(m.seconds.mean())))
        return out

    def pairs(self) -> List[Dict[str, Any]]:
        """Every two methods compared. ``p`` is corrected for the number of pairs, ``p_raw`` is not, and ``wins`` is
        the chance that a run of ``a`` scores higher than one of ``b``."""
        out = [dict(a=a.name, b=b.name, difference=float(a.scores.mean() - b.scores.mean()),
                    wins=stats.chance_of_winning(a.scores, b.scores), p_raw=stats.mann_whitney(a.scores, b.scores))
               for a, b in itertools.combinations(self.methods, 2)]
        for d, p in zip(out, stats.holm([d["p_raw"] for d in out])):
            d["p"] = p
        return out

    def findings(self) -> List[str]:
        """The comparison in words."""
        means = {m.name: float(m.scores.mean()) for m in self.methods}
        out = []
        for d in self.pairs():
            a, b, wins = d["a"], d["b"], d["wins"]
            if wins < 0.5:
                a, b, wins = b, a, 1 - wins
            if d["p"] < 0.05:
                usually = "usually " if means[a] < means[b] else ""      # a few very bad runs can lower the mean
                out.append(f"{a} {usually}scored higher than {b}: {self.number(means[a])} against {self.number(means[b])} on average "
                           f"({p_text(d['p'])}). A run of {a} beats a run of {b} {percent(wins)} of the time.")
            else:
                out.append(f"No clear difference between {d['a']} and {d['b']}: {self.number(means[d['a']])} against "
                           f"{self.number(means[d['b']])} on average ({p_text(d['p'])}).")
        return out

    def warnings(self) -> List[str]:
        """What a reader should know before trusting the comparison."""
        out = list(self.info["notes"])
        if self.missing:
            out.append("Not all runs have finished. Missing: " + ", ".join(f"{n} of {name}" for name, n in self.missing.items()) + ".")
        x = [m.experience.mean() for m in self.methods]
        if max(x) > 1.05 * min(x):
            out.append("The methods did not train on the same amount of experience: "
                       + ", ".join(f"{m.name} {steps(v)}" for m, v in zip(self.methods, x)) + " robot-steps.")
        t = [m.seconds.mean() for m in self.methods]
        if max(t) > 3 * min(t):
            out.append("The methods did not need the same computing time. Per run, on one core: "
                       + ", ".join(f"{m.name} {duration(v)}" for m, v in zip(self.methods, t)) + ".")
        pairs = len(self.methods) * (len(self.methods) - 1) // 2
        n = [len(m.scores) for m in self.methods]
        if pairs and any(stats.smallest_p(a, b, pairs) >= 0.05 for a, b in itertools.combinations(n, 2)):
            out.append("With so few runs, some differences cannot reach p < 0.05, however large they are. "
                       f"Use at least {stats.runs_needed(pairs)} runs of each method.")
        return out

    # -- charts ------------------------------------------------------------------------------
    def plot_curves(self, ax=None):
        """Score on the test layouts during training: the mean of the runs, with its 95% confidence interval."""
        from .report import plot_curves
        return plot_curves(self, ax)

    def plot_scores(self, ax=None):
        """The final score of every run, and the mean of each method with its 95% confidence interval."""
        from .report import plot_scores
        return plot_scores(self, ax)

    # -- files -------------------------------------------------------------------------------
    def save(self) -> List[str]:
        """Write the report, the charts and the tables in the folder of the comparison. Returns their paths."""
        from .report import save_charts, save_report, latex
        folder = self.folder
        tables = {
            "summary.csv": self.summary(),
            "pairs.csv": self.pairs(),
            "runs.csv": [dict(method=m.name, seed=s, score=v, sd_over_layouts=float(t.std(ddof=1)) if len(t) > 1 else math.nan,
                              experience=int(x), seconds=sec)
                         for m in self.methods for s, v, t, x, sec in zip(m.seeds, m.scores, m.trials, m.experience, m.seconds)],
            "layouts.csv": [dict(method=m.name, seed=s, layout=i + 1, score=float(v))
                            for m in self.methods for s, t in zip(m.seeds, m.trials) for i, v in enumerate(t)],
            "curves.csv": [dict(method=m.name, seed=s, experience=x, score=float(np.mean(v)))
                           for m in self.methods for s, r in zip(m.seeds, m.results) for x, v in zip(r["experience"], r["scores"])],
        }
        out = []
        for name, rows in tables.items():
            path = os.path.join(folder, name)
            if not rows:                     # one method has no pairs
                if os.path.exists(path):
                    os.remove(path)
                continue
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            out.append(path)
        path = os.path.join(folder, "summary.tex")
        with open(path, "w", encoding="utf-8") as f:
            f.write(latex(self))
        charts = save_charts(self)
        return [save_report(self, charts), *charts, *out, path]

    def files(self) -> List[str]:
        """The report, charts and tables that have been saved, without the training runs."""
        return sorted(p for ext in ("html", "png", "pdf", "csv", "tex") for p in glob.glob(os.path.join(glob.escape(self.folder), "*." + ext)))


def percent(v: float) -> str:
    return f"{100 * v:.0f}%"


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


def steps(v: float) -> str:
    return f"{v / 1e6:.3g} million" if v >= 1e6 else f"{float(f'{v:.3g}'):,.0f}"


def duration(seconds: float) -> str:
    return f"{seconds / 60:.1f} min" if seconds >= 60 else f"{seconds:.0f} s" if seconds >= 10 else f"{seconds:.1f} s"
