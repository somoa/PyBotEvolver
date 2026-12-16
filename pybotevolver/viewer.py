"""Matplotlib replay of a simulation (replaces the Swing ``ResultViewerGui``)."""
from __future__ import annotations

from typing import Optional

import numpy as np


def view(sim, evaluation=None, interval_ms: int = 30, save: Optional[str] = None, world: int = 0,
         steps_per_frame: int = 1, title: str = ""):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle, Rectangle

    w = sim.world
    env = sim.environment
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    lim = max(getattr(env, "forage_limit", 0) or 0, w.width / 2, w.height / 2) + 0.3
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_facecolor("#f7f7f2")
    if getattr(env, "forage_limit", 0):
        ax.add_patch(Circle((0, 0), env.forage_limit, fill=False, ls="--", color="#bbb"))
    for k in range(w.nest_pos.shape[1]):
        ax.add_patch(Circle(tuple(w.nest_pos[world, k]), w.nest_radius[world, k], color="#d9d9d9", zorder=0))
    for k in range(w.light_pos.shape[1]):
        ax.add_patch(Circle(tuple(w.light_pos[world, k]), w.light_radius[world, k], color="orange", zorder=1))
    for k in range(w.walls.shape[1]):
        cx, cy, ww, hh = w.walls[world, k]
        ax.add_patch(Rectangle((cx - ww / 2, cy - hh / 2), ww, hh, color="#4a6fa5", zorder=1))

    prey_sc = ax.scatter([], [], s=30, c="#22aacc", zorder=2)
    robots = [Circle((0, 0), w.robot_radius, fc="#888", ec="k", zorder=3) for _ in range(w.N)]
    for c in robots:
        ax.add_patch(c)
    heads, = ax.plot([], [], "k-", lw=1, zorder=4)
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace")
    ax.set_title(title)

    def draw():
        pe = w.prey_active[world] if w.P else np.zeros(0, bool)
        prey_sc.set_offsets(w.prey_pos[world][pe] if w.P else np.zeros((0, 2)))
        xs, ys = [], []
        for n, c in enumerate(robots):
            if not w.robot_active[world, n]:
                c.set_visible(False)
                continue
            p = w.robot_pos[world, n]
            c.center = tuple(p)
            col = w.body_color[world, n]
            c.set_facecolor("#e4572e" if w.carrying[world, n] >= 0 else (col if col.any() else "#888"))
            o = w.robot_ori[world, n]
            xs += [p[0], p[0] + np.cos(o) * w.robot_radius * 1.6, np.nan]
            ys += [p[1], p[1] + np.sin(o) * w.robot_radius * 1.6, np.nan]
        heads.set_data(xs, ys)
        fit = "" if evaluation is None else f"  fitness {float(np.asarray(evaluation.get_fitness())[world]):.3f}"
        info.set_text(f"step {w.time}/{w.steps}{fit}")
        return [prey_sc, heads, info] + robots

    def update(_):
        for _ in range(steps_per_frame):
            if w.time < w.steps:
                sim.step()
        return draw()

    frames = int(np.ceil(w.steps / steps_per_frame)) + 1
    anim = FuncAnimation(fig, update, frames=frames, interval=interval_ms, blit=False, repeat=False)
    if save:
        if save.endswith(".gif"):
            from matplotlib.animation import PillowWriter
            anim.save(save, writer=PillowWriter(fps=max(1, 1000 // interval_ms)))
        else:
            anim.save(save, fps=max(1, 1000 // interval_ms))
        plt.close(fig)
    else:
        plt.show()
    return anim
