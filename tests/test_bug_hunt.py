"""Mistakes found by reading and running the whole code base in December 2026."""
import os

import numpy as np
import pytest

from pybotevolver.config import Args, config_from_dict, load_config, parse_conf_string
from pybotevolver.experiment import evolve, make_simulator

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")
WHEELS = "actuators=(TwoWheelActuator_1=(classname=TwoWheelActuator, id=1))"
PERCEPTRON = "--controllers classname=NeuralNetworkController, network=(classname=Perceptron, inputs=auto, outputs=auto)"


def example(name, extra=None):
    return load_config(os.path.join(EXAMPLES, name), extra)


def experiment(sensor, robot="DifferentialDriveRobot", actuators=WHEELS, env="ScatteredEnvironment", more=PERCEPTRON):
    return parse_conf_string(f"""
        --environment classname={env}, steps=20
        --robots classname={robot}, numberofrobots=4, sensors=(s=({sensor}, id=1)), {actuators}
        --evaluation classname=EmptyEvaluationFunction
        --random-seed 1
        {more}""")


# ----------------------------------------------------------------------------- simulator
@pytest.mark.parametrize("sensor", ["RobotSensor", "WallRaySensor", "RobotRGBColorSensor"])
@pytest.mark.parametrize("numbers", ["", "numbersensors=8, "])
@pytest.mark.parametrize("option, cones", [("eyes=1", 2), ("eyesfront&back=1", 2), ("epucksensorsposition=1", 4),
                                           ("forcesensorposition=30", 1)])
def test_special_cone_positions_replace_the_number_of_cones(sensor, numbers, option, cones):
    sim = make_simulator(experiment(f"classname={sensor}, {numbers}{option}"), seeds=[1, 2])
    s = sim.robot.sensors[0]
    values = cones * (2 if sensor == "RobotRGBColorSensor" else 1)
    assert s.nn_values == s.n_values == sim.controller.network.n_inputs == values
    sim.set_genomes(np.zeros((2, sim.genome_length)))
    sim.run()
    assert s.readings.shape == (2, 4, values)


@pytest.mark.parametrize("sensor, values", [("WallRaySensor", 2), ("RobotRGBColorSensor", 4), ("RobotSensor", 6)])
def test_only_sensors_with_3d_cones_have_elevations(sensor, values):
    sim = make_simulator(experiment(f"classname={sensor}, numbersensors=2, elevations=(-45,0,45)", "MultirotorRobot",
                                    "actuators=(a=(classname=MultirotorActuator, id=1))", "AerialForageEnvironment"))
    sim.set_genomes(np.zeros(sim.genome_length))
    sim.run()
    s = sim.robot.sensors[0]
    assert s.nn_values == values and s.readings.shape == (1, 4, values)


def test_variation_keeps_negative_headings():
    cfg = experiment("classname=RobotHeadingSensor, range=9")
    plain = make_simulator(cfg)
    cfg["--variation"] = "level=0"
    varied = make_simulator(cfg)
    for sim in (plain, varied):
        sim.sense()
    assert plain.robot.sensors[0].readings.min() < 0
    assert np.allclose(plain.robot.sensors[0].readings, varied.robot.sensors[0].readings)


def test_two_nests_same_seed_same_prey():
    cfg = experiment("classname=PreySensor", env="TwoNestForageEnvironment")
    prey = make_simulator(cfg, seeds=[7, 8, 7, 7]).world.prey_pos
    assert np.array_equal(prey[0], prey[2]) and np.array_equal(prey[0], prey[3])
    assert not np.array_equal(prey[0], prey[1])
    assert np.array_equal(prey[1], make_simulator(cfg, seeds=[8]).world.prey_pos[0])     # whatever the other worlds are
    for nest in (-1, 1):
        assert (np.linalg.norm(prey - (nest, 0), axis=-1) >= 0.5).all()


def test_robots_of_no_group_stand_still():
    cfg = experiment("classname=KilobotLightSensor", "KilobotRobot", "actuators=(m=(classname=KilobotMotorActuator, id=1))",
                     more="--controllers classname=PolicyController, groups=(a=(robots=0, policy=(classname=ConstantPolicy)))")
    sim = make_simulator(cfg)
    before = sim.world.robot_pos.copy()
    sim.run()
    moved = np.linalg.norm(sim.world.robot_pos - before, axis=-1)[0]
    assert moved[0] > 0 and not moved[1:].any()


def test_graph_network_with_large_weights_without_numba():
    from pybotevolver.sim.kernels import _graph_step_py
    v = np.ones((1, 1, 3))
    _graph_step_py(v, np.full((1, 1, 1), -800.0), np.zeros((1, 1, 1), int), np.ones((1, 1), int), 2, 0)
    assert v[0, 0, 2] == pytest.approx(0)


# ----------------------------------------------------------------------------- evolution
def test_neat_never_loses_the_best_genome():
    from pybotevolver.evolution.neat import NEATPopulation, Species
    p = NEATPopulation(Args("size=4"), 1)
    p.fitness = np.array([1.0, 0, 0, 0, 0, 0, 0.9, 0.9, 0.9, 0.9])      # the best one has poor relatives
    for k, members in enumerate([range(6), [6], [7], [8], [9]]):
        s = Species(k, None)
        s.members = list(members)
        p.species.append(s)
    shares = {s.number: n for s, n in p._shares()}
    assert shares[0] == 1 and sum(shares.values()) == 4


# ----------------------------------------------------------------------------- experiment files
def test_whole_numbers_in_scientific_notation():
    a = Args("a=1e3, b=10.0, c=7".replace(" ", ""))
    assert [a.int(k) for k in "abc"] == [1000, 10, 7]


def test_empty_nested_section_survives_saving():
    cfg = parse_conf_string("--robots classname=X, sensors=(), n=1")
    cfg["--robots"].sub("sensors")
    again = parse_conf_string(cfg.to_conf())["--robots"]
    assert len(again.sub("sensors")) == 0 and again.int("n") == 1


def test_plugin_lists_in_yaml():
    from pybotevolver.registry import plugin_entries
    cfg = parse_conf_string("--plugins a.py, b.py")
    assert plugin_entries(config_from_dict({"plugins": ["a.py", "b.py"]})) == ["a.py", "b.py"]
    assert plugin_entries(config_from_dict(cfg.to_dict())) == ["a.py", "b.py"]


def test_plugins_with_the_same_name_in_two_folders(tmp_path):
    from pybotevolver.registry import available, load_plugins
    for d in ("one", "two"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "mine.py").write_text("from pybotevolver.registry import register\n"
                                              f"@register('reward')\nclass Reward_{d}: pass\n")
        load_plugins(parse_conf_string("--plugins mine.py", source=str(tmp_path / d / "x.conf")))
    assert {"Reward_one", "Reward_two"} <= set(available("reward"))


SMALL = ("--environment +steps=5 --executor classname=SequentialTaskExecutor "
         "--population classname=MuLambdaPopulation,size=6,generations=1,samples=1,lambda=2,elites=1")


def test_output_folder_with_spaces(tmp_path):
    from pybotevolver.cli import main
    folder = tmp_path / "my runs" / "a"
    main(["evolve", os.path.join(EXAMPLES, "phototaxis.conf"), "--set", SMALL, "--output", str(folder), "--quiet"])
    assert (folder / "populations" / "population0.npz").exists()
    main(["posteval", str(folder), "--samples", "2", "--workers", "1"])
    assert parse_conf_string("--output my runs/a --random-seed 1").value("--output") == "my runs/a"


# ----------------------------------------------------------------------------- deep RL
def test_caught_prey_gets_its_penalty():
    pytest.importorskip("gymnasium")
    from pybotevolver.rl.core import RobotSimulation
    cfg = example("predator_prey_rl.conf", "--environment +respawn=0,catchdistance=9")
    sim = RobotSimulation(cfg, worlds=2, steps=3)
    sim.reset()
    still = {g: np.zeros((2, sim.group_size(g), sim.n_outputs)) for g in sim.learn}
    first, second = sim.step(still)[1]["prey"], sim.step(still)[1]["prey"]
    assert (first < -5).all() and not second.any()       # a penalty of 1, times a scale of 10


def test_parallel_env_ends_robots_that_are_taken_out():
    pytest.importorskip("pettingzoo")
    from pybotevolver.rl.env import RobotParallelEnv
    env = RobotParallelEnv(example("predator_prey_rl.conf", "--environment +respawn=0,catchdistance=9"), steps=3)
    env.reset(seed=1)
    _, reward, ended, cut, _ = env.step({a: np.zeros(env.action_space(a).shape) for a in env.agents})
    prey = [a for a in ended if a.startswith("prey")]
    assert prey and all(ended[a] and reward[a] < -5 for a in prey)
    assert env.agents == [a for a in ended if not a.startswith("prey")] and not any(cut.values())


@pytest.fixture
def with_policy(tmp_path):
    """An experiment in its own folder with a plugin, and a robot that follows a policy file named from there."""
    pytest.importorskip("torch")
    from pybotevolver.rl.ppo import ActorCritic, save_actor_critic
    folder = tmp_path / "experiment"
    (folder / "given").mkdir(parents=True)
    (folder / "extra.py").write_text(
        "from pybotevolver.registry import register\n"
        "from pybotevolver.evolution.evaluation import PhototaxisEvaluationFunction\n"
        "@register('evaluation')\nclass MovedPluginEvaluation(PhototaxisEvaluationFunction): pass\n")
    cfg = example("phototaxis_rl.conf", "--robots +numberofrobots=3 --environment +steps=5 --plugins extra.py "
                  "--evaluation classname=MovedPluginEvaluation "
                  "--rl trainer=multigroup,timesteps=30,worlds=2,hidden=4,ppo=(n_steps=5)")
    cfg["--controllers"] = "classname=PolicyController"
    cfg.source = str(folder / "e.conf")
    c = make_simulator(cfg, steps=1).controller
    save_actor_critic(ActorCritic(c.n_inputs, c.n_outputs, (4,)), str(folder / "given" / "fixed.pt"))
    cfg["--controllers"] = ("classname=PolicyController, groups=(a=(robots=0, policy=(classname=TorchPolicy, file=given/fixed.pt)), "
                            "b=(robots=rest))")
    cfg.save(cfg.source)
    return cfg.source


def test_saved_rl_experiment_finds_its_files(with_policy, tmp_path, monkeypatch):
    from pybotevolver.rl.train import train_rl
    out = tmp_path / "out"
    train_rl(load_config(with_policy), output=str(out), quiet=True)
    monkeypatch.setattr("pybotevolver.registry._plugins_loaded", set())
    before = load_config(with_policy)["--controllers"].sub("groups").sub("a").sub("policy").str("file")
    for name in ("_policy.conf", "_arguments.conf"):
        cfg = load_config(str(out / name))
        sim = make_simulator(cfg, steps=1)
        file = sim.controller.group("a").policy.path()
        assert os.path.samefile(file, os.path.join(os.path.dirname(with_policy), before))
    assert os.path.exists(out / "policies" / "b.pt")


def test_saved_evolution_finds_its_policy_files(with_policy, tmp_path):
    cfg = load_config(with_policy, SMALL)
    cfg["--controllers"].sub("groups").sub("b").set("policy", Args("classname=NetworkPolicy"))
    cfg["--output"] = str(tmp_path / "evolved")
    evolve(cfg, quiet=True)
    for name in ("_showbest_current.conf", "_restartevolution.conf", "_arguments.conf", "show_best/showbest0.conf"):
        assert make_simulator(load_config(str(tmp_path / "evolved" / name)), steps=1).controller.group("a").policy.ready


def test_comparison_finds_policy_files(with_policy, tmp_path):
    from pybotevolver.comparison import compare
    res = compare({"RL": load_config(with_policy)}, str(tmp_path / "compared"), runs=1, samples=2, points=1, jobs=1, quiet=True)
    assert np.isfinite(res["RL"].scores).all()


def test_group_without_robots_is_not_trained(with_policy):
    from pybotevolver.rl.core import RobotSimulation
    cfg = load_config(with_policy, "--robots +numberofrobots=1")
    assert "b" not in RobotSimulation(cfg, worlds=1).learn
    with pytest.raises(ValueError, match="no robots"):
        RobotSimulation(cfg, worlds=1, learn=["b"])


def test_alternating_training_saves_one_file_per_checkpoint(tmp_path):
    pytest.importorskip("stable_baselines3")
    from pybotevolver.rl.train import train_rl
    cfg = example("heterogeneous_rl.conf", "--environment +steps=20 --rl trainer=alternating,rounds=4,worlds=2,timesteps=4000,"
                  "checkpoint=400,hidden=8,sb3=(n_steps=20,batch_size=40,n_epochs=1)")
    train_rl(cfg, output=str(tmp_path), quiet=True)
    steps = sorted(int(f[:-4].split("_")[1]) for f in os.listdir(tmp_path / "policies" / "checkpoints") if f.startswith("seekers"))
    assert len(steps) > 2 and len({s // 400 for s in steps}) == len(steps)
