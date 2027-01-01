"""Matplotlib replay of a simulation (replaces the Swing ``ResultViewerGui``)."""
from __future__ import annotations

from typing import Optional

import numpy as np


def view(sim, evaluation=None, interval_ms: int = 30, save: Optional[str] = None, world: int = 0,
         steps_per_frame: int = 1, title: str = "", follow: float = 0.0, rotate: float = 0.15):
    """Replay ``sim`` in a window, or save it (``save="run.gif"``). ``follow`` above 0 keeps the
    camera on the middle of the swarm and shows that many metres to each side (2D only). In 3D the camera
    turns slowly around the arena, ``rotate`` degrees per frame."""
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    w = sim.world
    fig = plt.figure(figsize=(8, 7) if w.dims == 3 else (7, 7))
    draw = _scene(fig, sim, evaluation, world, title, follow, rotate)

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


class Renderer:
    """Pictures of one world of a simulator, without a window: :meth:`frame` returns the present state as an
    array (height, width, 3) of bytes. It leaves Matplotlib's settings alone, so it is safe in a notebook."""

    def __init__(self, sim, evaluation=None, world: int = 0, title: str = "", follow: float = 0.0, size: int = 480):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        self.sim, self.world = sim, world
        figure = Figure(figsize=(7, 7), dpi=size / 7)
        self.canvas = FigureCanvasAgg(figure)
        self._draw = _scene(figure, sim, evaluation, world, title, follow, rotate=0)

    def frame(self) -> np.ndarray:
        self._draw()
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[..., :3].copy()


def _scene(fig, sim, *args, **kw):
    """Draw what does not move, and return the function that draws the rest again."""
    return (_scene3d if sim.world.dims == 3 else _scene2d)(fig, sim, *args, **kw)


def _scene2d(fig, sim, evaluation, world, title, follow, rotate):
    from matplotlib.patches import Circle, Rectangle

    w = sim.world
    env = sim.environment
    ax = fig.add_subplot()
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
    # big objects are drawn to scale, small prey as dots that stay visible
    big = [Circle((0, 0), w.prey_radius, fc="#22aacc", ec="k", zorder=2) for _ in range(w.num_prey if w.prey_radius > 0.06 else 0)]
    for c in big:
        ax.add_patch(c)
    if follow:
        ax.grid(color="#ddd", zorder=0)     # something to see the swarm move against
    robots = [Circle((0, 0), w.robot_radius, fc="#888", ec="k", zorder=3) for _ in range(w.num_robots)]
    for c in robots:
        ax.add_patch(c)
    heads, = ax.plot([], [], "k-", lw=1, zorder=4)
    broken, = ax.plot([], [], "x", color="k", ms=9, mew=2, zorder=5)     # robots that have stopped
    blind, = ax.plot([], [], "o", mfc="none", mec="#c2410c", ms=15, mew=2, zorder=5)   # and that lost sensors
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace")
    ax.set_title(title)

    def draw():
        pe = w.prey_active[world] if w.num_prey else np.zeros(0, bool)
        prey_sc.set_offsets(w.prey_pos[world][pe] if w.num_prey and not big else np.zeros((0, 2)))
        for c, p, there in zip(big, w.prey_pos[world], pe):
            c.center = tuple(p)
            c.set_visible(bool(there))
        if follow and w.robot_active[world].any():
            x, y = w.robot_pos[world][w.robot_active[world]].mean(0)
            ax.set_xlim(x - follow, x + follow)
            ax.set_ylim(y - follow, y + follow)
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
        text = _failed(sim, world, lambda mask, mark: mark.set_data(*w.robot_pos[world][mask].T), broken, blind)
        fit = "" if evaluation is None else f"  fitness {float(np.asarray(evaluation.fitness())[world]):.3f}"
        info.set_text(f"step {w.time}/{w.steps}{fit}{text}")
        return [prey_sc, heads, broken, blind, info] + robots + big

    return draw


def _failed(sim, world, place, broken, blind) -> str:
    """Mark the robots of ``--failures`` that have failed so far, and return the line that counts them."""
    f = getattr(sim, "failures", None)
    if f is None:
        return ""
    stopped, lost = f.broken[world], f.blind[world] & ~f.broken[world]
    place(stopped, broken)
    place(lost, blind)
    parts = [f"{m.sum()} {what}" for m, what in ((stopped, "stopped (x)"), (lost, "without sensors (o)")) if m.any()]
    return "\n" + ", ".join(parts) if parts else ""


def _sphere(ax, c, r, color, alpha, res=14):
    u, v = np.mgrid[0:2 * np.pi:complex(0, res * 2), 0:np.pi:complex(0, res)]
    ax.plot_surface(c[0] + r * np.cos(u) * np.sin(v), c[1] + r * np.sin(u) * np.sin(v), c[2] + r * np.cos(v),
                    color=color, alpha=alpha, linewidth=0, shade=True)


def _scene3d(fig, sim, evaluation, world, title, follow, rotate):
    w = sim.world
    env = sim.environment
    ax = fig.add_subplot(projection="3d")
    lim = max(w.boundary, getattr(env, "forage_limit", 0) or 0, 1.0)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    top = w.ceiling if w.ceiling > 0 else 2 * lim
    ax.set_zlim(0, top)
    try:
        ax.set_box_aspect((2 * lim, 2 * lim, top))
    except Exception:  # pragma: no cover - old matplotlib
        pass
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.set_title(title)
    # floor outline (boundary)
    if w.boundary > 0:
        a = np.linspace(0, 2 * np.pi, 120)
        ax.plot(w.boundary * np.cos(a), w.boundary * np.sin(a), 0, color="#bbb", lw=1)
    for k in range(w.nest_pos.shape[1]):
        c = (*w.nest_pos[world, k], w.nest_z[world, k])
        _sphere(ax, c, w.nest_radius[world, k], "#7fb069", 0.18)
    for k in range(w.obstacles.shape[1]):
        if w.obstacle_active[world, k] and w.obstacles[world, k, 3] > 0:
            _sphere(ax, w.obstacles[world, k, :3], w.obstacles[world, k, 3], "#4a6fa5", 0.55)

    prey_sc = ax.scatter([], [], [], s=18, c="#22aacc", depthshade=False)
    robot_sc = ax.scatter([], [], [], s=70, c="#555", edgecolors="k", depthshade=False)
    shadows = ax.scatter([], [], [], s=12, c="#cccccc", depthshade=False)
    heads, = ax.plot([], [], [], "k-", lw=1.2)
    broken, = ax.plot([], [], [], "x", color="k", ms=11, mew=2)
    blind, = ax.plot([], [], [], "o", mfc="none", mec="#c2410c", ms=15, mew=2)
    info = ax.text2D(0.02, 0.97, "", transform=ax.transAxes, va="top", family="monospace")
    azim = [ax.azim]

    def draw():
        if w.num_prey:
            pe = w.prey_active[world] & (w.prey_carrier[world] < 0)
            p = w.prey_pos[world][pe]
            prey_sc._offsets3d = (p[:, 0], p[:, 1], w.prey_z[world][pe])
        act = w.robot_active[world]
        rp = w.robot_pos[world][act]
        rz = w.robot_z[world][act]
        robot_sc._offsets3d = (rp[:, 0], rp[:, 1], rz)
        cols = np.where((w.carrying[world][act] >= 0)[:, None], np.array([[0.89, 0.34, 0.18]]),
                        np.where(w.collided[world][act][:, None], np.array([[0.1, 0.1, 0.1]]),
                                 np.array([[0.55, 0.55, 0.55]])))
        robot_sc.set_facecolor(cols)
        shadows._offsets3d = (rp[:, 0], rp[:, 1], np.zeros(len(rp)))
        o = w.robot_ori[world][act]
        L = w.robot_radius * 2.2
        xs = np.stack([rp[:, 0], rp[:, 0] + np.cos(o) * L, np.full(len(o), np.nan)], 1).ravel()
        ys = np.stack([rp[:, 1], rp[:, 1] + np.sin(o) * L, np.full(len(o), np.nan)], 1).ravel()
        zs = np.stack([rz, rz, np.full(len(o), np.nan)], 1).ravel()
        heads.set_data(xs, ys)
        heads.set_3d_properties(zs)
        fit = "" if evaluation is None else f"  fitness {float(np.asarray(evaluation.fitness())[world]):.3f}"
        text = _failed(sim, world, lambda mask, mark: mark.set_data_3d(*w.robot_pos[world][mask].T, w.robot_z[world][mask]),
                       broken, blind)
        info.set_text(f"step {w.time}/{w.steps}{fit}{text}")
        if rotate:
            azim[0] += rotate
            ax.view_init(elev=22, azim=azim[0])
        return [prey_sc, robot_sc, heads, broken, blind, info]

    return draw
