"""Networks of any shape: neurons joined by whatever connections the genome has.

NEAT (:mod:`pybotevolver.evolution.neat`) evolves both the weights and the shape. Other algorithms can
use :class:`GraphNetwork` too; for them it is a fully connected recurrent network.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ..config import Args
from ..registry import register
from ..sim import kernels
from ..sim.kernels import graph_step
from .networks import NeuralNetwork, sigmoid


@register("network", "NEATNetwork")
class GraphNetwork(NeuralNetwork):
    """Up to ``hidden_nodes`` hidden neurons, with any connections among inputs, hidden neurons and outputs.

    The genome is a table with one row for each hidden neuron and output, and one column for each
    possible source: the bias (always 1), the inputs, the hidden neurons and the outputs. **A weight
    of exactly 0 means that there is no connection.**

    Neurons are computed in order, hidden ones first. A connection from an earlier hidden neuron
    carries its value of this step; one from the same or a later neuron, or from an output, carries
    the value of the step before, which gives the network a memory."""

    def __init__(self, n_inputs, n_outputs, args):
        super().__init__(n_inputs, n_outputs, args)
        self.H = args.int("hidden_nodes", 10)
        self.rows, self.columns = self.H + n_outputs, 1 + n_inputs + self.H + n_outputs
        self.genome_length = self.rows * self.columns

    def table(self, genome: np.ndarray) -> np.ndarray:
        return np.asarray(genome, dtype=float).reshape(self.rows, self.columns)

    def set_weights(self, weights, n_robots):
        E = weights.shape[0]
        self.w = np.ascontiguousarray(np.asarray(weights, dtype=float).reshape(E, self.rows, self.columns))
        self.n_robots = n_robots
        # the sources of each neuron, packed at the front of its row, so that absent ones cost nothing
        on = self.w != 0
        self.counts = on.sum(-1)
        width = max(1, int(self.counts.max(initial=0)))
        self.sources = np.argsort(~on, axis=-1, kind="stable")[..., :width].copy()
        self.packed = np.take_along_axis(self.w, self.sources, -1)
        self.reset()

    def reset(self):
        self.values = np.zeros((self.w.shape[0], self.n_robots, self.columns))
        self.values[..., 0] = 1.0

    def propagate(self, x):
        v, first = self.values, 1 + self.n_inputs
        v[..., 1:first] = x
        if kernels.HAVE_NUMBA:
            graph_step(v, self.packed, self.sources, self.counts, first, self.H)
        else:
            for h in range(self.H):
                v[..., first + h] = sigmoid(np.einsum("es,ens->en", self.w[:, h], v))
            v[..., first + self.H:] = sigmoid(np.einsum("eos,ens->eno", self.w[:, self.H:], v))
        return v[..., first + self.H:].copy()


def network_shapes(controller) -> List[Optional[tuple]]:
    """The parts of a controller's genome, in order: ``(inputs, outputs, hidden)`` for a
    :class:`GraphNetwork`, and a number of genes for anything else that evolves."""
    out = []
    for item in evolved_networks(controller):
        net = item[1]
        out.append((net.n_inputs, net.n_outputs, net.H) if isinstance(net, GraphNetwork) else net.genome_length)
    rest = controller.genome_length - sum(net.genome_length for _, net in evolved_networks(controller))
    return out + ([rest] if rest else [])


def evolved_networks(controller) -> list:
    """(name of the robot group, network) of every network whose weights are in the genome."""
    if hasattr(controller, "network"):
        return [("all", controller.network)]
    return [(g.name, g.policy.network) for g in getattr(controller, "groups", []) if g.policy.genome_length]


class NetworkGraph:
    """The neurons and connections of one evolved :class:`GraphNetwork`.

    ``neurons`` lists (kind, label, layer), with the inputs in layer 0 and the outputs in the last
    one; ``links`` lists (from, to, weight, remembers), where ``remembers`` marks a connection that
    carries the value of the step before."""

    def __init__(self, net: GraphNetwork, genome: np.ndarray, inputs: Sequence[str], outputs: Sequence[str], name: str = "all"):
        self.name = name
        w, first, H = net.table(genome), 1 + net.n_inputs, net.H
        used = [h for h in range(H) if w[h].any() or w[:, first + h].any()]
        columns = list(range(first)) + [first + h for h in used] + list(range(first + H, net.columns))
        number = {c: i for i, c in enumerate(columns)}
        layer = {h: 1 for h in used}
        for h in used:                          # one further than the furthest neuron it listens to
            layer[h] = 1 + max([layer[s] for s in used if s < h and w[h, first + s]] or [0])
        last = 1 + max(layer.values(), default=0)
        self.neurons = [("bias", "bias", 0)] + [("input", s, 0) for s in inputs]
        self.neurons += [("hidden", f"hidden {k + 1}", layer[h]) for k, h in enumerate(used)]
        self.neurons += [("output", s, last) for s in outputs]
        self.links = [(number[c], number[first + r], float(w[r, c]), bool(c >= first and c - first >= min(r, H)))
                      for r, c in np.argwhere(w)]

    @property
    def hidden(self) -> int:
        return sum(k == "hidden" for k, _, _ in self.neurons)

    def positions(self) -> np.ndarray:
        """Where to draw each neuron: x from 0 (inputs) to 1 (outputs), y from 0 to 1."""
        layers = np.array([n[2] for n in self.neurons])
        out = np.zeros((len(layers), 2))
        out[:, 0] = layers / layers.max()
        for k in np.unique(layers):
            on = np.flatnonzero(layers == k)
            # hidden layers are shifted a little, each by its own amount, so that neurons do not hide connections
            shift = 0.8 * (k * 0.618 % 1 - 0.5) if 0 < k < layers.max() else 0.0
            out[on, 1] = 1 - (np.arange(len(on)) + 0.5 + shift) / len(on)
        return out

    def plot(self, ax=None):
        """Draw the network with Matplotlib: inputs on the left, outputs on the right. Blue connections
        excite and orange ones inhibit, thicker is stronger, and dashed ones carry the value of the
        step before, as do the rings, which join a neuron to itself. Returns the axes."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyArrowPatch
        from matplotlib.transforms import offset_copy
        if ax is None:
            ax = plt.subplots(figsize=(7, 0.8 + 0.42 * max(6, sum(n[2] == 0 for n in self.neurons))))[1]
        at = self.positions()
        for a, b, w, remembers in self.links:
            color, width = "#2a78d6" if w > 0 else "#eb6834", 0.6 + 2.4 * min(abs(w), 6) / 6
            if a == b:
                ax.plot(*at[a], "o", ms=13, mfc="none", mec=color, mew=width, zorder=1,
                        transform=offset_copy(ax.transData, ax.figure, 0, 9, units="points"))
                continue
            bend = 0.25 if remembers else 0.0
            ax.add_patch(FancyArrowPatch(at[a], at[b], arrowstyle="-", color=color, lw=width, alpha=0.8, zorder=1,
                                         ls="--" if remembers else "-", connectionstyle=f"arc3,rad={bend}"))
        for (kind, label, _), (x, y) in zip(self.neurons, at):
            ax.plot(x, y, "o", ms=13, mfc="white" if kind != "hidden" else "#d9d6cd", mec="#33312c", mew=1.2, zorder=2)
            if kind != "hidden":
                left = kind != "output"
                ax.annotate(label, (x, y), (-11 if left else 11, 0), textcoords="offset points", va="center",
                            ha="right" if left else "left", fontsize=9)
        ax.set(xlim=(-0.05, 1.05), ylim=(-0.02, 1.05))
        ax.axis("off")
        return ax


def _part_labels(parts, thing: str) -> List[str]:
    out = []
    for p in parts:
        source = getattr(p, thing, None) or getattr(getattr(p, "inner", None), thing, None)
        name = type(source).__name__.replace("Sensor", "").replace("Actuator", "")
        out += [f"{name} {i + 1}" if p.n > 1 else name for i in range(p.n)]
    return out


def network_graphs(controller, genome: np.ndarray, inputs: Optional[Sequence[str]] = None,
                   outputs: Optional[Sequence[str]] = None) -> List[NetworkGraph]:
    """The graph of every :class:`GraphNetwork` in a genome (one per robot group that evolves)."""
    inputs = inputs or _part_labels(controller.inputs, "sensor")
    outputs = outputs or _part_labels(controller.outputs, "actuator")
    out, k = [], 0
    for name, net in evolved_networks(controller):
        if isinstance(net, GraphNetwork):
            out.append(NetworkGraph(net, genome[k:k + net.genome_length], inputs, outputs, name))
        k += net.genome_length
    if not out:
        raise ValueError("Only networks evolved with classname=GraphNetwork can be drawn")
    return out
