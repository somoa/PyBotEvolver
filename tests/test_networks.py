import numpy as np
import pytest

from pybotevolver.config import Args
from pybotevolver.controllers import networks
from pybotevolver.sim import kernels


def _run(net, x, steps=5):
    outs = []
    for _ in range(steps):
        outs.append(net.propagate(x).copy())
    return np.stack(outs)


@pytest.mark.parametrize("cls,args", [(networks.CTRNNMultilayer, "hidden_nodes=4"),
                                      (networks.MultilayerPerceptron, "hidden_nodes=3")])
def test_compiled_matches_numpy(cls, args, monkeypatch):
    rng = np.random.default_rng(1)
    E, N, A, C = 3, 2, 5, 2
    net = cls(A, C, Args(args))
    w = rng.normal(0, 2, (E, net.genome_length))
    x = rng.random((E, N, A))
    net.set_weights(w, N)
    a = _run(net, x)
    monkeypatch.setattr(networks, "HAVE_NUMBA", False)
    net2 = cls(A, C, Args(args))
    net2.set_weights(w, N)
    b = _run(net2, x)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def test_genome_lengths():
    assert networks.CTRNNMultilayer(10, 3, Args("")).genome_length == 103  # as JBotEvolver
    assert networks.MultilayerPerceptron(4, 2, Args("hidden_nodes=5")).genome_length == 5 * 5 + 6 * 2
