"""CMA-ES, NEAT and the networks of any shape that NEAT evolves."""
import numpy as np
import pytest

from pybotevolver import train, evolved_networks, load_config, make_simulator, parse_conf_string
from pybotevolver.cli import main
from pybotevolver.config import Args
from pybotevolver.controllers import graph
from pybotevolver.evolution.cmaes import CMAESPopulation
from pybotevolver.evolution.neat import History, NEATPopulation, NeatGenome
from pybotevolver.sim import kernels

NET = "network=(classname=GraphNetwork, hidden_nodes=4, inputs=auto, outputs=auto)"
CONF = """
--robots classname=DifferentialDriveRobot, num_robots=3,
  sensors=(RobotSensor_1=(classname=RobotSensor, range=2, num_sensors=4, id=1)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))
--controllers classname=NeuralNetworkController, %s
--environment classname=ScatteredEnvironment, arena=1, steps=40
--evaluation classname=AggregationEvaluationFunction
--executor classname=SequentialTaskExecutor
--random-seed 5
"""
CMA = "--population classname=CMAESPopulation, size=12, episodes=2, generations=6"
NEAT = "--population classname=NEATPopulation, size=20, episodes=2, generations=8, add_neuron=0.5, add_connection=0.5, species=4"


# ------------------------------------------------------------------------------- CMA-ES
def ellipsoid(x):
    """Long and narrow, along axes that are not the genes. Lowest at 1."""
    n = x.shape[-1]
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(n, n)))[0]
    return (10 ** (4 * np.arange(n) / (n - 1)) * ((x - 1) @ turn) ** 2).sum(-1)


def minimise(f, n, generations, **extra):
    pop = CMAESPopulation(Args(",".join(f"{k}={v}" for k, v in {"size": 12, **extra}.items())), n)
    pop.create_random_population()
    for _ in range(generations):
        pop.set_fitness(-f(pop.genomes))
        pop.create_next_generation()
    return f(pop.mean)


def test_cmaes_solves_problems_where_genes_must_change_together():
    assert minimise(ellipsoid, 8, 400) < 1e-8
    assert minimise(ellipsoid, 8, 400, separable=1) > 1e-6          # one step per gene is not enough here


def test_separable_cmaes_solves_long_genomes():
    assert minimise(lambda x: ((x - 1) ** 2).sum(-1), 200, 600, separable=1, size=20) < 1e-3


def test_cmaes_starts_like_the_others_and_stays_within_the_limits():
    pop = CMAESPopulation(Args("size=400"), 30)
    pop.create_random_population()
    assert not pop.genomes[0].any() and pop.genomes[1:].std() == pytest.approx(2, abs=0.1) and abs(pop.genomes.mean()) < 0.1
    for _ in range(60):                                             # always better further away
        pop.set_fitness(pop.genomes.sum(1))
        pop.create_next_generation()
        assert np.abs(pop.genomes).max() <= 10 and np.isfinite(pop.sigma)
    assert pop.mean.mean() > 9


def test_cmaes_chooses_its_population_size():
    assert CMAESPopulation(Args(""), 100).size == 18 and CMAESPopulation(Args("size=40"), 100).size == 40


@pytest.mark.parametrize("bad", ["size=3", "size=10,mu=6", "size=10,sigma=0"])
def test_bad_cmaes_settings_are_refused(bad):
    with pytest.raises(ValueError):
        CMAESPopulation(Args(bad), 5)


# ------------------------------------------------------------------------------- networks of any shape
def network(links, inputs=2, outputs=1, hidden=2):
    net = graph.GraphNetwork(inputs, outputs, Args(f"hidden_nodes={hidden}"))
    table = np.zeros((net.rows, net.columns))
    for row, column, w in links:
        table[row, column] = w
    net.set_weights(table.reshape(1, -1), 1)
    return net


def s(x):
    return 1 / (1 + np.exp(-x))


def test_graph_network_computes_each_neuron_in_order():
    # columns: bias, input 1, input 2, hidden 1, hidden 2, output; rows: hidden 1, hidden 2, output
    net = network([(0, 1, 2.0), (0, 4, 1.5), (1, 3, -1.0), (1, 1, 0.5), (2, 0, 0.3), (2, 4, 3.0), (2, 5, 1.0)])
    h2 = out = 0.0
    for x in ([1.0, 0.0], [0.2, 0.9], [0.7, 0.1]):
        h1 = s(2 * x[0] + 1.5 * h2)                                 # hidden 2 comes later: its last value
        h2 = s(-h1 + 0.5 * x[0])
        out = s(0.3 + 3 * h2 + out)
        assert net.propagate(np.array([[x]]))[0, 0, 0] == pytest.approx(out)
    net.reset()
    assert net.propagate(np.zeros((1, 1, 2)))[0, 0, 0] == pytest.approx(s(0.3 + 3 * s(-0.5)))


def test_compiled_graph_network_matches_numpy(monkeypatch):
    if not kernels.HAVE_NUMBA:
        pytest.skip("needs Numba")
    rng = np.random.default_rng(0)
    net = graph.GraphNetwork(3, 2, Args("hidden_nodes=4"))
    w = rng.normal(0, 2, (5, net.genome_length)) * (rng.random((5, net.genome_length)) < 0.4)
    x = rng.random((6, 5, 3, 3))

    def run():
        net.set_weights(w, 3)
        return np.stack([net.propagate(v) for v in x])
    fast = run()
    monkeypatch.setattr(kernels, "HAVE_NUMBA", False)
    assert np.allclose(fast, run(), atol=1e-12)


# ------------------------------------------------------------------------------- NEAT
def test_the_same_change_gets_the_same_number():
    h = History([(2, 1, 3), 2])
    first = h.link(1, 3)
    assert h.link(1, 3) == first and h.link(1, 3, True) != first and h.n_plain == 2
    n = h.neuron(first, set())
    assert h.neuron(first, set()) == n and h.neuron(first, {n}) != n


def grow(shapes=((3, 2, 6),), generations=40, **extra):
    """NEAT with random fitness, so that every kind of change piles up."""
    args = dict(size=30, add_neuron=0.5, add_connection=0.8, enable_connection=0.2, **extra)
    pop = NEATPopulation(Args(",".join(f"{k}={v}" for k, v in args.items())), 0)
    pop._set_shapes(list(shapes))
    pop.create_random_population()
    rng = np.random.default_rng(1)
    for _ in range(generations):
        pop.set_fitness(rng.random(pop.size))
        pop.create_next_generation()
        assert len(pop.genomes) == len(pop.members) == pop.size
    return pop


def test_grown_networks_run_as_neat_means_them():
    pop, shape = grow(), (3, 2, 6)
    h, net = pop.history, graph.GraphNetwork(3, 2, Args("hidden_nodes=6"))
    xs = np.random.default_rng(2).random((5, 3))
    most = 0
    for g, vector in zip(pop.members, pop.genomes):
        order = g.hidden(h)
        most = max(most, len(order))
        assert len(order) <= shape[2]
        # the slow and obvious way, straight from the list of connections
        now = {n: 0.0 for n in h.fixed[0] + order}
        net.set_weights(vector[None], 1)
        for x in xs:
            before = dict(now)
            now.update(zip(h.sources(0), [1.0, *x]))
            for n in order + h.outputs(0):
                now[n] = s(sum(w * (before if h.links[i].remembers else now)[h.links[i].source]
                               for i, (w, on) in g.links.items() if on and h.links[i].target == n))
            assert net.propagate(x[None, None])[0, 0] == pytest.approx([now[n] for n in h.outputs(0)])
    assert most == shape[2]


def test_networks_without_memory_and_with_several_controllers():
    pop = grow(shapes=((3, 2, 4), (2, 1, 4), 3), recurrent=0)
    assert not any(link.remembers for link in pop.history.links)
    assert pop.genomes.shape[1] == 6 * 10 + 5 * 8 + 3
    for a, b, _ in pop.history.links:
        assert pop.history.net_of[a] == pop.history.net_of[b]
    assert np.ptp(pop.genomes[:, -3:], axis=0).min() > 0            # the other genes evolve too


def test_children_take_the_shape_of_the_better_parent():
    a = NeatGenome({0: [1.0, True], 1: [2.0, True], 5: [3.0, True]}, np.zeros(1))
    b = NeatGenome({0: [-1.0, True], 1: [-2.0, False], 7: [9.0, True]}, np.ones(1))
    children = [NEATPopulation._cross(a, b, np.random.default_rng(k)) for k in range(200)]
    assert all(list(c.links) == [0, 1, 5] and c.links[5] == [3.0, True] for c in children)
    assert {c.links[0][0] for c in children} == {1.0, -1.0} and {float(c.plain[0]) for c in children} == {0.0, 1.0}
    assert 0.6 < np.mean([not c.links[1][1] for c in children]) < 0.9
    assert a.links[0] == [1.0, True]


def test_species_separate_shapes_and_the_best_genome_survives():
    pop = grow(generations=15, species=5)
    assert len(pop.species) > 1
    pop.set_fitness(np.arange(pop.size) == 7)
    best = pop.genomes[7].copy()
    pop.create_next_generation()
    assert (pop.genomes == best).all(1).any()
    plain, split = pop.members[0].copy(), pop.members[0].copy()
    assert pop.distance(plain, split) == 0
    split.links[10 ** 6] = [1.0, True]
    assert pop.distance(plain, split) == 1


def test_neat_needs_a_network_that_can_change():
    with pytest.raises(ValueError, match="GraphNetwork"):
        train(parse_conf_string(CONF % "network=(classname=CTRNNMultilayer, inputs=auto, outputs=auto)" + NEAT), quiet=True).population


# ------------------------------------------------------------------------------- both
@pytest.mark.parametrize("population", [CMA, NEAT, CMA + ", separable=1"])
def test_resuming_gives_the_same_run(tmp_path, population):
    cfg = parse_conf_string(CONF % NET + population + f"\n--output {tmp_path / 'run'}")
    whole = train(cfg, quiet=True).population
    again = train(load_config(str(tmp_path / "run" / "show_best" / "showbest3.conf")), quiet=True).population
    assert np.array_equal(whole.genomes, again.genomes) and np.array_equal(whole.fitness, again.fitness)


def test_sensor_genes_evolve_with_neat():
    conf = (CONF % NET).replace("num_sensors=4,", "num_sensors=4, evolvable_range=1,")
    pop = train(parse_conf_string(conf + NEAT), quiet=True).population
    assert pop.history.n_plain == make_simulator(parse_conf_string(conf), steps=1).genome_length - (4 + 2) * (1 + 4 + 4 + 2) > 0


def test_drawing_the_network_and_the_command_line(tmp_path, capsys):
    out = str(tmp_path / "run")
    cfg = parse_conf_string(CONF % NET + NEAT + f"\n--output {out}")
    pop = train(cfg, quiet=True).population
    g, = evolved_networks(cfg)
    assert len(g.links) == np.count_nonzero(pop.best_genome)
    assert [n[1] for n in g.neurons if n[0] == "output"] == ["TwoWheel 1", "TwoWheel 2"]
    layer = [n[2] for n in g.neurons]
    assert all(layer[a] < layer[b] for a, b, _, remembers in g.links if not remembers)
    main(["network", out, "--save", str(tmp_path / "net.png")])
    assert "hidden neurons" in capsys.readouterr().out and (tmp_path / "net.png").stat().st_size > 1000
    other = parse_conf_string(CONF % "network=(classname=MLP, inputs=auto, outputs=auto)" + CMA + f"\n--output {tmp_path / 'cma'}")
    train(other, quiet=True).population
    with pytest.raises(SystemExit):
        main(["network", str(tmp_path / "cma"), "--no-plot"])


@pytest.mark.parametrize("name", ["cmaes.conf", "neat.conf"])
def test_examples(example, name):
    cfg = load_config(example(name), "--population +size=8,generations=3,episodes=1")
    cfg.sections.pop("--output")
    assert np.isfinite(train(cfg, quiet=True).population.best_fitness)
