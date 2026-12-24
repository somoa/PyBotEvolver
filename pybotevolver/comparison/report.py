"""Charts and written report of a comparison."""
from __future__ import annotations

import base64
import html
import os
from typing import List

import numpy as np

from . import stats
from .results import Results, duration, p_text, percent, steps

# told apart by colour-blind readers in this order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {"font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
         "pdf.fonttype": 42, "figure.facecolor": "white", "axes.facecolor": "white"}


def _color(res: Results, m) -> str:
    return COLORS[[x["name"] for x in res.info["methods"]].index(m.name)]     # the same in all charts


def _axes(ax, size):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt
    with plt.rc_context(STYLE):
        return plt.subplots(figsize=size, layout="constrained")[1]


def plot_curves(res: Results, ax=None):
    ax = _axes(ax, (6.4, 3.8))
    for m in res.methods:
        x, y = m.curve()
        color, mean = _color(res, m), y.mean(axis=0)
        if len(y) > 1:
            half = stats.t_quantile(0.95, len(y) - 1) * y.std(axis=0, ddof=1) / np.sqrt(len(y))
            ax.fill_between(x, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)
        ax.plot(x, mean, color=color, linewidth=2, label=m.name, solid_capstyle="round")
    ax.set_xlim(0, None)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}K" if v else "0")
    ax.set_xlabel("Training experience (steps of all robots)")
    ax.set_ylabel(f"{res.score_name} on test layouts")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    if len(res.methods) > 1:
        ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=min(3, len(res.methods)), borderaxespad=0.2)
    return ax


def plot_scores(res: Results, ax=None):
    ax = _axes(ax, (6.4, 0.9 + 0.62 * len(res.methods)))
    rng = np.random.default_rng(0)
    for k, m in enumerate(res.methods):
        n = len(m.scores)
        spread = rng.permutation(np.linspace(-0.2, 0.2, n)) if n > 1 else np.zeros(1)
        ax.scatter(m.scores, k + spread, s=36, color=_color(res, m), alpha=0.65, edgecolor="white", linewidth=0.8, zorder=2)
        low, high = stats.mean_interval(m.scores)
        if n > 1:
            ax.plot([low, high], [k, k], color=INK, linewidth=2, solid_capstyle="round", zorder=3)
        ax.scatter([m.scores.mean()], [k], marker="D", s=44, color=INK, edgecolor="white", linewidth=1.2, zorder=4)
    ax.set_yticks(range(len(res.methods)), [m.name for m in res.methods])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_ylim(len(res.methods) - 0.5, -0.5)
    ax.set_xlabel(f"{res.score_name} on test layouts")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    return ax


def save_charts(res: Results) -> List[str]:
    """Each chart as a picture and as a PDF, which stays sharp at any size. Needs Matplotlib."""
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        import matplotlib
    except ImportError:
        return []
    out = []
    # without pyplot, so that the charts of a notebook are left alone
    for name, plot, size in (("learning_curves", plot_curves, (6.4, 3.8)),
                             ("final_scores", plot_scores, (6.4, 0.9 + 0.62 * len(res.methods)))):
        with matplotlib.rc_context(STYLE):
            fig = Figure(figsize=size, layout="constrained")
            FigureCanvasAgg(fig)
            plot(res, fig.add_subplot())
            for ext in ("png", "pdf"):
                path = os.path.join(res.folder, f"{name}.{ext}")
                fig.savefig(path, dpi=200)
                out.append(path)
    return out


# ------------------------------------------------------------------------------- words
def method_text(res: Results) -> str:
    """How the comparison was done, ready to adapt for a paper."""
    n, ms = sorted({len(m.scores) for m in res.methods}), res.methods
    runs = f"{n[0]}" if len(n) == 1 else f"{n[0]} to {n[-1]}"
    x = [m.experience.mean() for m in ms]
    same = max(x) <= 1.05 * min(x)
    out = (f"Each method was trained {runs} times with different random seeds"
           + (f", for about {steps(float(np.mean(x)))} robot-steps per run" if same else "")
           + f". The final controller of every run was then tested on the same {res.info['samples']} random layouts, which "
             "were not used for training, and the score of a run is its average over them. "
             "For evolution, the final controller is the best genome of the last generation. "
             "We report the mean over the runs with its 95% confidence interval (Student's t).")
    if len(ms) > 1:
        out += (" Methods were compared with two-sided exact Mann-Whitney U tests on the scores of the runs"
                + (", with Holm's correction for the number of pairs" if len(ms) > 2 else "")
                + ". The effect size is Vargha and Delaney's A, the chance that a run of one method scores higher than a run "
                  "of the other.")
    return out


def _tex(s: str) -> str:
    special = {"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(special.get(c) or ("\\" + c if c in "&%$#_{}" else c) for c in s)


def latex(res: Results) -> str:
    """The summary as a LaTeX table (it uses the booktabs package)."""
    lines = [r"% needs \usepackage{booktabs}", r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Method & Runs & Mean & 95\% CI & SD & Median \\", r"\midrule"]
    lines += [f"{_tex(s['method'])} & {s['runs']} & {res.number(s['mean'])} & [{res.number(s['low'])}, {res.number(s['high'])}] & "
              f"{res.number(s['sd'])} & {res.number(s['median'])} \\\\" for s in res.summary()]
    lines += [r"\bottomrule", r"\end{tabular}"]
    if len(res.methods) > 1:
        lines += ["", r"\begin{tabular}{llrrr}", r"\toprule", r"A & B & Mean difference & $P(A > B)$ & $p$ \\", r"\midrule"]
        lines += [f"{_tex(d['a'])} & {_tex(d['b'])} & {res.number(d['difference'])} & {d['wins']:.2f} & "
                  f"{'$<$ 0.001' if d['p'] < 0.001 else format(d['p'], '.3f')} \\\\" for d in res.pairs()]
        lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


CSS = """
body { font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: #191919; background: #fff; max-width: 780px; margin: 0 auto; padding: 32px 20px 60px; }
h1 { font-size: 27px; line-height: 1.25; margin: 0 0 16px; } h2 { font-size: 19px; margin: 34px 0 8px; }
img { width: 100%; height: auto; } figure { margin: 12px 0; } figcaption, .soft { color: #666; font-size: 14px; }
.scroll { overflow-x: auto; } table { border-collapse: collapse; width: 100%; font-size: 14.5px; }
th { text-align: left; color: #666; font-weight: 500; border-bottom: 1px solid #c2c2c2; } td { border-bottom: 1px solid #e7e7e7; }
th, td { padding: 6px 12px 6px 0; vertical-align: top; } .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.note { background: #fff6e0; border-radius: 8px; padding: 10px 16px; } .note p { margin: 4px 0; }
pre { background: #f6f6f6; border-radius: 8px; padding: 12px; overflow-x: auto; font-size: 13px; }
summary { cursor: pointer; padding: 4px 0; } @media print { details, .note { break-inside: avoid; } }
"""


def _table(head, rows) -> str:
    """``head``: (title, is a number) of every column."""
    def cell(tag, v, num):
        return f"<{tag}{' class=num' if num else ''}>{html.escape(str(v))}</{tag}>"
    return ("<div class=scroll><table><thead><tr>" + "".join(cell("th", t, n) for t, n in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(cell("td", v, n) for v, (_, n) in zip(r, head)) + "</tr>" for r in rows)
            + "</tbody></table></div>")


def save_report(res: Results, charts: List[str]) -> str:
    """``report.html``: one file with everything in it, to read, print or copy from."""
    esc = html.escape
    pictures = {os.path.basename(p): p for p in charts}

    def picture(name, about):
        if name not in pictures:
            return ""
        with open(pictures[name], "rb") as f:
            data = base64.b64encode(f.read()).decode()
        return f'<figure><img alt="{esc(about)}" src="data:image/png;base64,{data}"><figcaption>{esc(about)}</figcaption></figure>'

    several = len(res.methods) > 1
    out = [f"<h1>{esc(res.title)}</h1>"]
    out += [f"<p>{esc(f)}</p>" for f in res.findings()]
    notes = res.warnings()
    if notes:
        out.append("<div class=note>" + "".join(f"<p>{esc(n)}</p>" for n in notes) + "</div>")
    out.append("<h2>Final scores</h2>")
    out.append(picture("final_scores.png", "Each dot is one training run. The diamond is the mean of the runs, and the black line "
                                           "its 95% confidence interval."))
    out.append(_table([("Method", 0), ("Runs", 1), ("Mean", 1), ("95% interval", 1), ("SD", 1), ("Median", 1), ("Worst to best", 1)],
                      [(s["method"], s["runs"], res.number(s["mean"]), f"{res.number(s['low'])} to {res.number(s['high'])}", res.number(s["sd"]),
                        res.number(s["median"]), f"{res.number(s['worst'])} to {res.number(s['best'])}") for s in res.summary()]))
    if several:
        out.append("<h2>Are the differences real?</h2>")
        out.append(_table([("A", 0), ("B", 0), ("A minus B", 1), ("A beats B", 1), ("p", 1)],
                          [(d["a"], d["b"], res.number(d["difference"]), percent(d["wins"]), p_text(d["p"]).replace("p = ", "").replace("p ", ""))
                           for d in res.pairs()]))
        out.append("<p class=soft><i>A beats B</i> is the chance that a run of A scores higher than a run of B: 50% means equally good. "
                   "<i>p</i> says how often two equally good methods would differ at least this much by chance. Below 0.05 it is usually called "
                   "significant. A higher <i>p</i> does not prove that the methods are equal.</p>")
    out.append("<h2>Learning curves</h2>")
    out.append(picture("learning_curves.png", "Score on the test layouts during training: mean of the runs, with its 95% confidence interval."))
    out.append(_table([("Method", 0), ("Robot-steps per run", 1), ("Training time per run, on one core", 1)],
                      [(s["method"], f"{s['experience']:,.0f}", duration(s["seconds"])) for s in res.summary()]))
    out.append(f"<h2>Method</h2><p>{esc(method_text(res))}</p>")
    out.append("<p class=soft>This compares the methods with the settings below. Other settings may change the order.</p>")
    out += [f"<details><summary>Settings of {esc(m.name)}</summary><pre>{esc(m.info['conf'])}</pre></details>" for m in res.methods]
    if several:
        out.append("<h2>References</h2><p class=soft>H. B. Mann and D. R. Whitney, <i>On a test of whether one of two random variables is "
                   "stochastically larger than the other</i>, Annals of Mathematical Statistics, 1947.<br>")
        if len(res.methods) > 2:
            out.append("S. Holm, <i>A simple sequentially rejective multiple test procedure</i>, Scandinavian Journal of Statistics, 1979.<br>")
        out.append("A. Vargha and H. D. Delaney, <i>A critique and improvement of the CL common language effect size statistics of "
                   "McGraw and Wong</i>, Journal of Educational and Behavioral Statistics, 2000.</p>")
    path = os.path.join(res.folder, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write('<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                f"<title>{esc(res.title)}</title><style>{CSS}</style></head><body>" + "\n".join(out) + "</body></html>")
    return path
