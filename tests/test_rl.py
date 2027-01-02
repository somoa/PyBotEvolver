
import numpy as np
import pytest

from pybotevolver import parse_conf_string, make_simulator, load_config
from pybotevolver.controllers.policies import parse_robot_selection
from pybotevolver.rl.core import RobotSimulation, rl_config

PHOTO = """
--robots classname=DifferentialDriveRobot, num_robots={n},
    sensors=(LightTypeSensor_1=(classname=LightTypeSensor, range=5, num_sensors=4, angle=90, id=1)),
    actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))
--controllers {controllers}
--environment classname=PhototaxisEnvironment, arena=1, width=4, height=4, steps={steps}
--evaluation classname=PhototaxisEvaluationFunction
--random-seed 3
"""

SINGLE = "classname=PolicyController, network=(inputs=auto, outputs=auto)"
TWO_GROUPS = ("classname=PolicyController, network=(inputs=auto, outputs=auto), groups=("
              "seekers=(robots=0-1, color=red, reward=(classname=PhototaxisEvaluationFunction)),"
              "avoiders=(robots=rest, reward=(classname=PhotophobiaEvaluationFunction)))")


def cfg(n=1, controllers=SINGLE, steps=50):
    return parse_conf_string(PHOTO.format(n=n, controllers=controllers, steps=steps))


def test_robot_selection():
    taken = np.zeros(6, dtype=bool)
    assert parse_robot_selection("all", 6, taken).all()
    assert parse_robot_selection("0-2", 6, taken).tolist() == [1, 1, 1, 0, 0, 0]
    assert parse_robot_selection("1;4", 6, taken).tolist() == [0, 1, 0, 0, 1, 0]
    assert parse_robot_selection("odd", 6, taken).tolist() == [0, 1, 0, 1, 0, 1]
    assert parse_robot_selection("9", 6, taken).sum() == 0
    taken[:2] = True
    assert parse_robot_selection("rest", 6, taken).tolist() == [0, 0, 1, 1, 1, 1]


def test_overlapping_groups_are_rejected():
    c = cfg(n=3, controllers="classname=PolicyController, groups=(a=(robots=0-1), b=(robots=1-2))")
    with pytest.raises(ValueError, match="more than one group"):
        make_simulator(c, steps=1)


def test_phototaxis_environment_layout():
    sim = make_simulator(cfg(n=3, controllers="classname=DummyController"), seed=list(range(20)))
    w = sim.world
    d = np.linalg.norm(w.robot_pos - w.light_pos[:, :1], axis=-1)
    assert w.light_pos.shape == (20, 1, 2)
    assert (d >= 1.5 - 1e-9).mean() > 0.95  # nearly every robot starts far enough
    assert np.allclose(d, sim.environment.start_distance)


def test_rewards_add_up_to_fitness():
    s = RobotSimulation(cfg(n=2, steps=60), num_envs=5, seed=1)
    assert s.learn == ["all"]
    obs, infos = s.reset()
    assert infos == {} and obs["all"].shape == (5, 2, 4) and obs["all"].dtype == np.float32
    rng = np.random.default_rng(0)
    total = np.zeros((5, 2))
    for t in range(60):
        obs, r, gone, done, info = s.step({"all": rng.uniform(-1, 1, (5, 2, 2))})
        total += r["all"]
        assert done.shape == (5,) and (done == (t == 59)).all() and not gone["all"].any()
    robot_fitness = s.rewards["all"].evaluation.robot_fitness()
    assert np.allclose(total, robot_fitness, atol=1e-5)          # per-robot rewards (sharing=auto)
    assert np.allclose(total.mean(1), info["fitness"], atol=1e-5)


def test_team_and_final_rewards():
    c = cfg(n=2, steps=30, controllers=SINGLE + ", policy=(classname=SB3Policy), "
            "reward=(classname=PhototaxisEvaluationFunction, sharing=team, mode=final)")
    s = RobotSimulation(c, num_envs=3)
    s.reset()
    for t in range(30):
        _, r, _, done, info = s.step({"all": np.ones((3, 2, 2))})
        if not done.all():
            assert np.all(r["all"] == 0)
    assert np.allclose(r["all"], info["fitness"][:, None])


def test_rl_config_converts_evolution_experiments(example):
    c = load_config(example("forage.conf"))
    rc = rl_config(c)
    assert rc["--controllers"].classname() == "PolicyController"
    s = RobotSimulation(c, num_envs=2)
    evo = make_simulator(c, steps=1)
    assert s.n_inputs == evo.controller.network.n_inputs
    assert s.n_outputs == evo.controller.network.n_outputs


def test_heterogeneous_evolution_with_network_policies():
    c = cfg(n=4, controllers="classname=PolicyController, groups=("
            "a=(robots=0-1, policy=(classname=NetworkPolicy, network=(classname=Perceptron))),"
            "b=(robots=rest, policy=(classname=NetworkPolicy, network=(classname=MultilayerPerceptron, hidden_nodes=3))))")
    sim = make_simulator(c, seed=[0, 1])
    assert sim.controller.evolvable
    assert sim.genome_length == (4 + 1) * 2 + ((4 + 1) * 3 + (3 + 1) * 2)
    sim.set_genomes(np.random.default_rng(0).normal(size=(2, sim.genome_length)))
    sim.run(10)
    from pybotevolver.evolution.executor import evaluate_worlds
    f = evaluate_worlds(c, np.zeros((3, sim.genome_length)), [0, 1, 2], [0, 0, 0], 0)
    assert f.shape == (3,)


def test_untrained_group_fails_clearly():
    sim = make_simulator(cfg(), steps=2)
    with pytest.raises(RuntimeError, match="no trained"):
        sim.run()
