"""Behaviour descriptions, behaviour maps, novelty search and MAP-Elites."""
import os

import numpy as np
import pytest

from pybotevolver import behaviour_map, best_genome, train, load_config, make_simulator, parse_conf_string
from pybotevolver.cli import main
from pybotevolver.config import Args
from pybotevolver.evolution.behaviour import FEATURES, create_behaviour
from pybotevolver.evolution.diversity import BehaviourMap, MapElitesPopulation, NoveltySearchPopulation
from pybotevolver.evolution.evolution import genome_length
from pybotevolver.evolution.executor import ParallelTaskExecutor, SequentialTaskExecutor

CONF = """
--robots classname=DifferentialDriveRobot, num_robots=3,
  sensors=(RobotSensor_1=(classname=RobotSensor, range=2, num_sensors=4, id=1)),
  actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))
--controllers classname=NeuralNetworkController, network=(classname=CTRNNMultilayer, inputs=auto, outputs=auto)
--environment classname=ScatteredEnvironment, arena=1, steps=40
--evaluation classname=AggregationEvaluationFunction
--behaviour classname=SwarmBehaviour, features=speed;turning
--executor classname=SequentialTaskExecutor
--random-seed 5
"""
MAP = "--population classname=MapElitesPopulation, size=12, episodes=2, generations=7, bins=5, resample=3"
NOVELTY = "--population classname=NoveltySearchPopulation, size=12, episodes=2, generations=5, neighbours=4, archive_rate=0.3"


def describe(features, robots=2, extra=""):
    cfg = parse_conf_string(f"""--robots classname=DifferentialDriveRobot, num_robots={robots},
          actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1, max_speed=0.1))
        --controllers classname=DummyController
        --environment classname=ScatteredEnvironment, width=4, height=2, steps=10""")
    sim = make_simulator(cfg)
    return sim.world, create_behaviour(sim, Args(f"features={features}{extra}")), sim


# ------------------------------------------------------------------------------- behaviour
def test_speed_and_turning_are_shares_of_what_the_motors_allow():
    w, b, sim = describe("speed;turning")
    w.robot_pos[0, 0, 0] += 0.1 * w.dt                    # one at top speed, the other still
    w.robot_ori[0, 1] += 0.5 * w.dt * 0.2 / 0.1           # half the turn of two opposite wheels
    b.update(sim)
    assert b.behaviour()[0] == pytest.approx([0.5, 0.25])
    b.update(sim)                                         # a still step halves the averages
    assert b.behaviour()[0] == pytest.approx([0.25, 0.125])


def test_positions():
    w, b, sim = describe("finalx;finaly;spread;neighbour;centre;alignment")
    w.robot_pos[0], w.robot_ori[0] = [[0.5, 0.5], [0.1, 0.5]], [0, np.pi]
    b.update(sim)
    assert b.behaviour()[0] == pytest.approx([0.575, 0.75, 0.2, 0.4, (np.hypot(0.5, 0.5) + np.hypot(0.1, 0.5)) / 2, 0], abs=1e-9)


def test_limits_stretch_a_feature_and_robots_that_do_not_exist_are_ignored():
    w, b, sim = describe("spread;centre", extra=",low=0;0.2,high=0.5;0.6")
    w.robot_active[0, 1], b.robots = False, np.array([1])
    w.robot_pos[0] = [[0.4, 0], [1e6, 1e6]]
    b.update(sim)
    assert b.behaviour()[0] == pytest.approx([0, 0.5])


def test_every_feature_works_in_2d_and_3d(example):
    names = ";".join(FEATURES)
    for conf in ("forage.conf", "aerial_forage.conf", "kilobot.conf", "crazyflie.conf"):
        cfg = load_config(example(conf))
        sim = make_simulator(cfg, seed=[1, 2], steps=15)
        sim.set_genomes(np.random.default_rng(0).normal(0, 2, (2, sim.genome_length)))
        b = create_behaviour(sim, Args(f"features={names}"))
        sim.add_callback(b)
        sim.run()
        v = b.behaviour()
        assert v.shape == (2, len(FEATURES)) and np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1


@pytest.mark.parametrize("bad", ["features=nope", "features=speed,low=1,high=0", "features=speed;spread,low=0;0;0"])
def test_bad_behaviours_are_refused(bad):
    with pytest.raises(ValueError):
        create_behaviour(make_simulator(parse_conf_string(CONF)), Args(bad))


def test_describing_behaviour_does_not_change_the_fitness():
    cfg = parse_conf_string(CONF)
    g = np.random.default_rng(0).normal(0, 2, (6, genome_length(cfg)))
    plain = SequentialTaskExecutor(Args("max_batch=4")).evaluate(cfg, g, [1, 2, 3], noise_seed=3)
    f, how = SequentialTaskExecutor(Args("max_batch=4")).evaluate(cfg, g, [1, 2, 3], noise_seed=3, behaviour=True)
    assert np.array_equal(plain, f) and how.shape == (6, 3, 2)
    ex = ParallelTaskExecutor(Args("workers=2,max_batch=4"))
    try:
        f2, how2 = ex.evaluate(cfg, g, [1, 2, 3], noise_seed=3, behaviour=True)
    finally:
        ex.close()
    assert np.allclose(f, f2) and np.allclose(how, how2)


# ------------------------------------------------------------------------------- map
def test_map_keeps_the_best_of_each_cell():
    m = BehaviourMap((4, 2), 1)
    assert m.add(np.array([[1.], [2.], [3.]]), np.array([5., 7., 6.]), np.array([[.1, .1], [.2, .4], [1., 1.]])) == 2
    assert m.cells() == [(0, 0), (3, 1)] and m.genome((0, 0)) == [2.]
    assert m.coverage == 2 / 8 and m.qd_score == 13
    assert m.add(np.array([[4.]]), np.array([6.9]), np.array([[0., 0.]])) == 0
    for cell in [(1, 0), (4, 0), (-1, 0), (0,)]:
        with pytest.raises(LookupError):
            m.genome(cell)


def test_solutions_are_good_and_different():
    m = BehaviourMap((10, 10), 1)
    b = np.array([[.05, .05], [.15, .05], [.95, .95], [.95, .05]])
    m.add(np.arange(4.)[:, None], np.array([1, .95, .9, .1]), b)
    assert m.solutions(2) == [(0, 0), (9, 9)]
    assert m.solutions(9) == [(0, 0), (9, 9), (1, 0)]      # the last one is too bad to count


# ------------------------------------------------------------------------------- algorithms
def test_map_elites_tests_the_whole_map_again_on_new_samples():
    cfg = parse_conf_string(CONF + MAP)
    from pybotevolver.evolution.evolution import create_evolution
    seen = []

    def look(pop):
        seen.append((pop.retest, len(pop.genomes), int(pop.map.filled.sum()), tuple(pop.sample_seeds())))
        assert pop.best_fitness == pop.highest == np.nanmax(pop.map.fitness)
        if pop.retest:                                    # nothing is left from the old samples
            assert set(pop.map.fitness[pop.map.filled]) <= set(pop.fitness)
    create_evolution(cfg, quiet=True).run(look)
    assert [s[0] for s in seen] == [False, False, False, True, False, False, True]
    assert seen[3][1] == seen[2][2] and seen[6][1] == seen[5][2]
    assert seen[0][3] == seen[2][3] != seen[3][3] == seen[5][3] != seen[6][3]


def test_novelty_is_the_distance_to_the_nearest_behaviours():
    pop = NoveltySearchPopulation(Args("size=4,neighbours=2,archive_rate=0,elites=0,parents=1,novelty_weight=1"), 1)
    pop.genomes, pop.behaviours = np.arange(4.)[:, None], np.array([[0.], [.1], [.2], [1.]])
    pop.set_fitness([3, 2, 1, 0])
    assert pop.novelty == pytest.approx([.15, .1, .15, .85])
    pop.create_next_generation()
    assert pop.genomes[0] == 0                            # the fittest survives, the odd one is the parent
    assert np.all(np.abs(pop.genomes[1:] - 3) < 5) and len(pop.genomes) == 4
    plain = NoveltySearchPopulation(Args("size=4,novelty_weight=0"), 1)
    plain.genomes, plain.behaviours = pop.genomes, np.random.rand(4, 1)
    plain.set_fitness([0, 3, 1, 2])
    assert plain.scores() == pytest.approx([0, 1, 1 / 3, 2 / 3])


@pytest.mark.parametrize("population", [MAP, NOVELTY])
def test_resuming_gives_the_same_run(tmp_path, population):
    def run(name, extra=""):
        cfg = parse_conf_string(CONF + population + extra + f"\n--output {tmp_path / name}")
        return train(cfg, quiet=True).population
    whole = run("whole")
    run("half")
    half = tmp_path / "half"                             # go back to generation 2 and continue
    restart = load_config(str(half / "show_best" / "showbest2.conf"))
    again = train(restart, quiet=True).population
    assert np.array_equal(whole.genomes, again.genomes) and np.array_equal(whole.fitness, again.fitness)
    if population is MAP:
        assert np.array_equal(whole.map.fitness, again.map.fitness, equal_nan=True)
    else:
        assert len(whole.archive) and np.array_equal(whole.archive, again.archive)


def test_maps_of_saved_runs_and_the_command_line(tmp_path, capsys):
    out = str(tmp_path / "map")
    pop = train(parse_conf_string(CONF + MAP + f"\n--output {out}"), quiet=True).population
    cfg = load_config(os.path.join(out, "_showbest_current.conf"))
    m = behaviour_map(cfg)
    assert np.array_equal(m.fitness, pop.map.fitness, equal_nan=True) and m.names == ["speed", "turning"]
    assert np.array_equal(best_genome(cfg), m.genome(m.cells()[0]))
    with pytest.raises(ValueError):
        behaviour_map(cfg, bins=3)
    cell = ";".join(map(str, m.cells()[-1]))
    main(["map", out, "--save", str(tmp_path / "map.png")])
    assert "cells filled" in capsys.readouterr().out and (tmp_path / "map.png").stat().st_size > 1000
    main(["posteval", out, "--cell", cell, "--samples", "3", "--workers", "1"])
    with pytest.raises(SystemExit):
        main(["posteval", out, "--cell", "99;0"])


def test_plain_evolution_can_be_mapped_too(tmp_path):
    base = "--population size=12, episodes=1, generations=3, elites=2, lambda=3"
    pop = train(parse_conf_string(CONF + base + f"\n--output {tmp_path / 'a'}"), quiet=True).population
    cfg = load_config(str(tmp_path / "a" / "_showbest_current.conf"))
    small, all3 = behaviour_map(cfg, generation=0, bins=(4, 3)), behaviour_map(cfg, bins="4;3")
    assert all3.bins == (4, 3) and all3.filled[small.filled].all()
    assert np.nanmax(all3.fitness) >= pop.best_fitness
    without = CONF.replace("--behaviour classname=SwarmBehaviour, features=speed;turning", "")
    train(parse_conf_string(without + base + f"\n--output {tmp_path / 'b'}"), quiet=True).population
    with pytest.raises(ValueError, match="--behaviour"):
        behaviour_map(load_config(str(tmp_path / "b" / "_showbest_current.conf")))
    with pytest.raises(ValueError, match="--behaviour"):
        train(parse_conf_string(without + MAP), quiet=True).population


def test_detour_example(example):
    cfg = load_config(example("detour.conf"), "--population +size=8,generations=2")
    cfg.sections.pop("--output")
    sim = make_simulator(cfg, seed=[1, 2])
    assert np.allclose(sim.world.robot_pos[:, 0], [0, -1.2]) and np.allclose(sim.world.light_pos[:, 0], [0, 1.5])
    assert np.allclose(sim.world.robot_ori, np.pi / 2)
    assert isinstance(train(cfg, quiet=True).population, MapElitesPopulation)
