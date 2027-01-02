"""Neural networks evaluated for all worlds and robots at once.

Every world has its own genome (shape (E, G)); robots inside a world share it
(homogeneous swarm), so activations are computed with batched ``einsum`` calls.
Genome layouts are identical to the Java classes, so weights evolved with JBotEvolver
can be loaded as they are.
"""
from __future__ import annotations

import numpy as np

from ..config import Args
from ..registry import register
from ..sim.kernels import ctrnn_start, ctrnn_step, mlp_step, HAVE_NUMBA


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))


class NeuralNetwork:
    def __init__(self, n_inputs: int, n_outputs: int, args: Args):
        self.n_inputs = n_inputs
        self.n_outputs = n_outputs
        self.args = args
        self.genome_length = 0
        self.weights = None
        # reproduce JBotEvolver's approximate exp (jafama expQuick) for Java-evolved weights
        self.java_math = args.bool("java_math")

    def set_weights(self, weights: np.ndarray, n_robots: int) -> None:
        """weights: (E, genome_length)."""
        raise NotImplementedError

    def reset(self) -> None:
        pass

    def propagate(self, inputs: np.ndarray) -> np.ndarray:
        """inputs (E, N, I) -> outputs (E, N, O) in [0, 1]."""
        raise NotImplementedError

    def spec(self) -> dict:
        """The network of the first world as plain numbers, for ``pybotevolver export``. See
        :mod:`pybotevolver.deploy.runtime` for the kinds of network it can describe."""
        raise NotImplementedError(f"{type(self).__name__} networks cannot be exported yet")


@register("network")
class CTRNNMultilayer(NeuralNetwork):
    TIME_STEP = 0.2
    TAU = 2.5

    def __init__(self, n_inputs, n_outputs, args):
        super().__init__(n_inputs, n_outputs, args)
        self.H = args.int("hidden_nodes", 5)
        A, B, C = n_inputs, self.H, n_outputs
        self.genome_length = (A + 1) * B + B * B + (B + 1) * C + B
        # JBotEvolver never reset the output layer between steps (its state is accumulated);
        # keep that behaviour for compatibility unless reset_outputs=1
        self.reset_outputs = args.bool("reset_outputs")

    def set_weights(self, weights, n_robots):
        A, B, C = self.n_inputs, self.H, self.n_outputs
        E = weights.shape[0]
        w = np.asarray(weights, dtype=float)
        i = 0
        c = np.ascontiguousarray
        self.w_ih = c(w[:, i:i + A * B].reshape(E, B, A)); i += A * B
        self.w_hh = c(w[:, i:i + B * B].reshape(E, B, B)); i += B * B
        self.b_h = c(w[:, i:i + B]); i += B
        self.tau = c(10.0 ** (-1.0 + self.TAU * (w[:, i:i + B] + 10.0) / 20.0)); i += B
        self.w_ho = c(w[:, i:i + B * C].reshape(E, C, B)); i += B * C
        self.b_o = c(w[:, i:i + C]); i += C
        self.n_robots = n_robots
        self.reset()

    def spec(self):
        return dict(kind="ctrnn", w_ih=self.w_ih[0].tolist(), w_hh=self.w_hh[0].tolist(), b_h=self.b_h[0].tolist(),
                    rate=(self.TIME_STEP / self.tau[0]).tolist(), w_ho=self.w_ho[0].tolist(),
                    b_o=self.b_o[0].tolist(), accumulate=not self.reset_outputs)

    def reset(self):
        E = self.w_ih.shape[0]
        self.h = np.zeros((E, self.n_robots, self.H))
        self.out = np.zeros((E, self.n_robots, self.n_outputs))
        self._z = None                          # sigmoid(h + b_h), which the compiled step keeps

    def propagate(self, x):
        if HAVE_NUMBA or self.java_math:
            if self._z is None:
                self._z = np.empty_like(self.h)
                ctrnn_start(self.h, self.b_h, self._z, self.java_math)
            ctrnn_step(np.ascontiguousarray(x), self.w_ih, self.w_hh, self.b_h, self.tau, self.w_ho, self.b_o,
                       self.h, self._z, self.out, self.TIME_STEP, not self.reset_outputs, self.java_math)
            return self.out
        h = self.h
        z = sigmoid(h + self.b_h[:, None, :])
        delta = -h + np.einsum("eba,ena->enb", self.w_ih, x) + np.einsum("ebc,enc->enb", self.w_hh, z)
        h = h + delta * (self.TIME_STEP / self.tau[:, None, :])
        self.h = h
        z = sigmoid(h + self.b_h[:, None, :])
        acc = np.einsum("ecb,enb->enc", self.w_ho, z)
        if not self.reset_outputs:
            acc = acc + self.out
        self.out[:] = sigmoid(acc + self.b_o[:, None, :])
        return self.out


@register("network", "MulitlayerPerceptron", "MLP")
class MultilayerPerceptron(NeuralNetwork):
    def __init__(self, n_inputs, n_outputs, args):
        super().__init__(n_inputs, n_outputs, args)
        self.H = args.int("hidden_nodes", 5)
        A, B, C = n_inputs, self.H, n_outputs
        self.genome_length = (A + 1) * B + (B + 1) * C

    def set_weights(self, weights, n_robots):
        A, B, C = self.n_inputs, self.H, self.n_outputs
        E = weights.shape[0]
        w = np.asarray(weights, dtype=float)
        hid = w[:, :B * (A + 1)].reshape(E, B, A + 1)
        out = w[:, B * (A + 1):B * (A + 1) + C * (B + 1)].reshape(E, C, B + 1)
        c = np.ascontiguousarray
        self.b_h, self.w_ih = c(hid[..., 0]), c(hid[..., 1:])
        self.b_o, self.w_ho = c(out[..., 0]), c(out[..., 1:])

    def spec(self):
        return dict(kind="layers", layers=[
            dict(w=self.w_ih[0].tolist(), b=self.b_h[0].tolist(), activation="sigmoid"),
            dict(w=self.w_ho[0].tolist(), b=self.b_o[0].tolist(), activation="sigmoid")])

    def propagate(self, x):
        if HAVE_NUMBA or self.java_math:
            out = np.empty(x.shape[:2] + (self.n_outputs,))
            mlp_step(np.ascontiguousarray(x), self.w_ih, self.b_h, self.w_ho, self.b_o, out, self.java_math)
            return out
        h = sigmoid(np.einsum("eba,ena->enb", self.w_ih, x) + self.b_h[:, None, :])
        return sigmoid(np.einsum("ecb,enb->enc", self.w_ho, h) + self.b_o[:, None, :])


@register("network")
class Perceptron(NeuralNetwork):
    """Single layer network (no hidden layer): bias + weights per output."""

    def __init__(self, n_inputs, n_outputs, args):
        super().__init__(n_inputs, n_outputs, args)
        self.genome_length = (n_inputs + 1) * n_outputs

    def set_weights(self, weights, n_robots):
        E = weights.shape[0]
        w = np.asarray(weights, dtype=float)[:, :self.genome_length].reshape(E, self.n_outputs, self.n_inputs + 1)
        self.b, self.w = w[..., 0], w[..., 1:]

    def spec(self):
        return dict(kind="layers", layers=[dict(w=self.w[0].tolist(), b=self.b[0].tolist(), activation="sigmoid")])

    def propagate(self, x):
        return sigmoid(np.einsum("eoi,eni->eno", self.w, x) + self.b[:, None, :])
