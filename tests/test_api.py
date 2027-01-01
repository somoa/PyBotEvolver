"""The public Python API: experiments, training, simulators, Gymnasium environments, and what became of the old names."""
import numpy as np
import pytest

import pybotevolver as pb
from pybotevolver.config import OLD_KEYS


def small_experiment(**more):
    return pb.Experiment(
        robot=pb.Thymio2(num_robots=3, sensors=[pb.ThymioProximity(), pb.RobotSensor(range=1, num_sensors=4)]),
        environment=pb.Scattered(width=2, height=2, arena=True, steps=40), evaluation=pb.Aggregation(distance=1),
        population=pb.MuLambda(size=8, lambda_=2, episodes=2, generations=3, elites=1), **more)


# ---------------------------------------------------------------------- experiments

def test_experiment_from_components_is_an_experiment_file(tmp_path):
    exp = small_experiment(seed=4, output="runs/x")
    exp.save(str(tmp_path / "x.conf"))
    again = pb.load_config(str(tmp_path / "x.conf"))
    assert exp.random_seed == again.random_seed == 4
    for c in (exp, again):
        sim = pb.make_simulator(c)
        assert sim.world.num_robots == 3
        assert [type(s).__name__ for s in sim.robot.sensors] == ["ThymioProximitySensor", "RobotSensor"]
        assert len(sim.robot.actuators) == 1         # the motors of a Thymio
    a, b = (pb.evaluate(c, np.full(pb.make_simulator(c).genome_length, 0.3), episodes=3, workers=1) for c in (exp, again))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("call, message", [
    (lambda: pb.Thymio2(num_robot=3), "num_robots"),
    (lambda: pb.train(small_experiment(), generation=3), "generations"),
    (lambda: pb.Thymio2(3), ""),
    (lambda: pb.Experiment(robot=pb.Scattered(), environment=pb.Scattered()), ""),
])
def test_mistakes_are_errors(call, message):
    with pytest.raises(TypeError, match=message):
        call()


def test_ambiguous_short_name_lists_the_long_ones():
    with pytest.raises(AttributeError, match="PhototaxisEnvironment.*PhototaxisEvaluationFunction|"
                                             "PhototaxisEvaluationFunction.*PhototaxisEnvironment"):
        pb.Phototaxis


def test_own_class():
    from pybotevolver.evolution.evaluation import EvaluationFunction

    class StepsOfATrial(EvaluationFunction):
        def update(self, simulator):
            self.total += 1

    with pytest.raises(TypeError, match="register"):
        pb.Experiment(robot=pb.Thymio2(), environment=pb.Scattered(), evaluation=StepsOfATrial)
    pb.register("evaluation")(StepsOfATrial)
    exp = pb.Experiment(robot=pb.Thymio2(sensors=[pb.ThymioProximity()]), environment=pb.Scattered(width=2, height=2, steps=7),
                        evaluation=StepsOfATrial)
    genome = np.zeros(pb.make_simulator(exp).genome_length)
    np.testing.assert_array_equal(pb.evaluate(exp, genome, episodes=2, workers=1), [7, 7])


# ---------------------------------------------------------------------- training

def test_train_evolution(tmp_path):
    exp, before = small_experiment(), small_experiment().to_conf()
    result = pb.train(exp, generations=4, seed=5, quiet=True)
    assert exp.to_conf() == before                              # the experiment of the caller stays as it was
    assert (result.method, result.state, len(result.history)) == ("evolution", "done", 4)
    assert set(result.history[0]) == {"iteration", "steps", "seconds", "score", "mean", "low", "high"}
    assert all(r["low"] <= r["mean"] <= r["high"] for r in result.history)
    assert [r["steps"] for r in result.history] == [8 * 2 * 40 * 3 * k for k in (1, 2, 3, 4)]
    scores = result.evaluate(episodes=5)
    folder = result.save(str(tmp_path / "saved"))
    np.testing.assert_array_equal(pb.evaluate(pb.load_config(folder), episodes=5), scores)
    again = pb.train(exp, generations=4, seed=5, quiet=True, output=str(tmp_path / "a folder"))
    np.testing.assert_array_equal(again.best_genome, result.best_genome)
    np.testing.assert_array_equal(pb.best_genome(pb.load_config(str(tmp_path / "a folder"))), result.best_genome)


def test_callback_stops_training():
    seen = []
    result = pb.train(small_experiment(), quiet=True, callback=lambda r: seen.append(r.score) or len(seen) < 2)
    assert result.state == "stopped" and len(result.history) == len(seen) == 2
    assert result.evaluate(episodes=2).shape == (2,)


def test_learning_curve_plot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ax = pb.train(small_experiment(), generations=2, quiet=True).plot()
    assert [line.get_label() for line in ax.get_lines()] == ["best", "average"]


def test_train_rl(tmp_path):
    pytest.importorskip("stable_baselines3")
    settings = dict(timesteps=1200, num_envs=2, quiet=True, seed=2)
    short = pb.load_config("examples/phototaxis_rl.conf", "--environment +steps=60 --rl +sb3=(n_steps=60, batch_size=60)")
    result = pb.train(short, **settings)
    assert result.method == "rl" and result.best_genome is None and len(result.history) >= 9
    scores = result.evaluate(episodes=3)
    folder = result.save(str(tmp_path / "saved"))
    del result                                                  # its temporary folder goes with it
    np.testing.assert_allclose(pb.evaluate(pb.load_config(folder), episodes=3), scores)


# ---------------------------------------------------------------------- ask and tell

@pytest.mark.parametrize("algorithm", ["CMAES", "MuLambda", "MuPlusLambda"])
def test_ask_and_tell(algorithm):
    es = getattr(pb, algorithm)(genome_length=4, size=20, seed=1)
    for k in range(60):
        x = es.ask()
        assert x.shape == (20, 4)
        np.testing.assert_array_equal(es.ask(), x)              # the same until tell
        score = -((x - 1) ** 2).sum(axis=1)
        first = score.max() if k == 0 else first
        es.tell(score)
    assert es.best_fitness > first
    with pytest.raises(ValueError, match="20"):
        es.tell(np.zeros(3))


def test_ask_and_tell_with_behaviours():
    me = pb.MapElites(genome_length=3, size=20, seed=1)
    for _ in range(5):
        x = me.ask()
        me.tell(-np.abs(x).sum(1), behaviours=1 / (1 + np.exp(-x[:, :2])))
    assert me.map.filled.sum() > 5


def test_neat_needs_an_experiment():
    with pytest.raises((TypeError, ValueError), match="NEAT"):
        pb.NEAT(genome_length=3)


# ---------------------------------------------------------------------- simulators

def test_reset_repeats_or_changes_the_layouts():
    exp = small_experiment()
    genome = np.random.default_rng(0).uniform(-1, 1, pb.make_simulator(exp).genome_length)
    sim = pb.make_simulator(exp, seed=3, num_envs=4, genome=genome)
    sim.run()
    first = sim.world.robot_pos.copy()
    assert first.shape == (4, 3, 2)
    sim.reset()
    assert sim.world.time == 0
    sim.run()
    assert not np.array_equal(sim.world.robot_pos, first)
    sim.reset(seed=3)
    sim.run()
    np.testing.assert_array_equal(sim.world.robot_pos, first)


@pytest.mark.parametrize("example", ["aggregation", "forage", "predator_prey", "collective_transport", "aerial_forage", "kilobot"])
def test_simulators_do_not_change_each_others_noise(example):
    def simulator(seed):
        sim = pb.make_simulator(pb.load_config(f"examples/{example}.conf"), seed=seed, num_envs=3, steps=40)
        sim.set_genomes(np.random.default_rng(0).standard_normal((3, sim.genome_length)) * 2)
        return sim

    alone = simulator(5)
    alone.run()
    first, second, other = simulator(5), simulator(5), simulator(6)
    for _ in range(40):
        for sim in (first, other, second):
            sim.step()
    for sim in (first, second):
        np.testing.assert_array_equal(sim.world.robot_pos, alone.world.robot_pos)
        np.testing.assert_array_equal(sim.world.prey_pos, alone.world.prey_pos)
    assert not np.array_equal(other.world.robot_pos, alone.world.robot_pos)


def test_noise_of_the_kernels():
    from pybotevolver.sim.kernels import noise_source, normal_pair, permutation, random
    noise = noise_source(np.random.default_rng(1))
    u = np.array([random(noise) for _ in range(20000)])
    z = np.array([normal_pair(noise) for _ in range(10000)])
    assert 0 <= u.min() and u.max() < 1
    assert u.mean() == pytest.approx(0.5, abs=0.01) and u.std() == pytest.approx(12 ** -0.5, abs=0.01)
    np.testing.assert_allclose(z.mean(0), 0, atol=0.04)
    np.testing.assert_allclose(np.cov(z.T), np.eye(2), atol=0.06)
    orders = np.array([permutation(noise, 3) for _ in range(6000)])
    assert np.unique(orders, axis=0, return_counts=True)[1] == pytest.approx(np.full(6, 1000), abs=150)


def test_pettingzoo_seeding():
    pytest.importorskip("pettingzoo")
    from pettingzoo.test import parallel_seed_test
    from pybotevolver.rl import RobotParallelEnv
    parallel_seed_test(lambda: RobotParallelEnv("examples/heterogeneous_rl.conf", steps=50), num_cycles=60)


def test_step_without_weights_says_so():
    with pytest.raises(ValueError, match="no weights"):
        pb.make_simulator(small_experiment()).step()


# ---------------------------------------------------------------------- Gymnasium

@pytest.fixture
def gym():
    gymnasium = pytest.importorskip("gymnasium")
    import pybotevolver.rl  # noqa: F401
    return gymnasium


@pytest.mark.parametrize("task, robots", [("Phototaxis", 1), ("Aggregation", 5), ("Foraging", 3)])
def test_registered_tasks(gym, task, robots):
    from gymnasium.utils.env_checker import check_env
    env = gym.make(f"pybotevolver/{task}-v0", steps=10).unwrapped
    assert env.action_space.shape == (env.simulation.n_outputs * robots,)
    check_env(env, skip_render_check=True)
    assert gym.make_vec(f"pybotevolver/{task}-v0", num_envs=3).num_envs == 3


def test_any_experiment_as_a_gymnasium_task(gym):
    env = gym.make("pybotevolver/Experiment-v0", experiment=small_experiment())
    assert env.reset(seed=1)[0].shape == env.observation_space.shape


@pytest.mark.parametrize("mode", ["NEXT_STEP", "SAME_STEP", "DISABLED"])
def test_vector_environment_autoreset(gym, mode):
    mode = gym.vector.AutoresetMode[mode]
    envs = gym.make_vec("pybotevolver/Phototaxis-v0", num_envs=3, steps=5, autoreset_mode=mode)
    first, _ = envs.reset(seed=1)
    actions = np.zeros(envs.action_space.shape, np.float32)
    for k in range(5):
        obs, rewards, terminated, truncated, infos = envs.step(actions)
        assert truncated.all() == (k == 4) and not terminated.any() and rewards.shape == (3,)
    if mode.name == "SAME_STEP":
        assert "final_obs" in infos
    elif mode.name == "NEXT_STEP":
        _, rewards, _, truncated, _ = envs.step(actions)
        assert not truncated.any() and not rewards.any()
    else:
        envs.reset(options={"reset_mask": np.ones(3, bool)})
    *_, truncated, _ = envs.step(actions)
    assert not truncated.any()


def test_vector_environment_matches_single_ones(gym):
    """A world does the same, whatever runs beside it."""
    # without the noise of the wheels, which all the worlds draw from one generator
    exact = pb.Experiment(robot=pb.DifferentialDrive(sensors=[pb.LightType(range=5, num_sensors=4, angle=90)],
                                                     actuators=[pb.TwoWheel(noise=0)]),
                          environment=pb.PhototaxisEnvironment(width=4, height=4, arena=True, steps=8),
                          evaluation=pb.PhototaxisEvaluationFunction())
    envs = gym.make_vec("pybotevolver/Experiment-v0", experiment=exact, num_envs=2)
    together, _ = envs.reset(seed=[11, 12])
    singles = [gym.make_vec("pybotevolver/Experiment-v0", experiment=exact, num_envs=1) for _ in range(2)]
    for k, env in enumerate(singles):
        np.testing.assert_allclose(env.reset(seed=[11 + k])[0][0], together[k], atol=1e-6)
    actions = np.array([[0.5, 0.2], [-0.3, 0.9]], np.float32)
    for _ in range(8):
        obs, rewards, *_ = envs.step(actions)
        for k, env in enumerate(singles):
            o, r, *_ = env.step(actions[k:k + 1])
            np.testing.assert_allclose(o[0], obs[k], atol=1e-6)
            assert r[0] == pytest.approx(rewards[k], abs=1e-6)


def test_render(gym):
    pytest.importorskip("matplotlib")
    env = gym.make("pybotevolver/Phototaxis-v0", render_mode="rgb_array")
    env.reset(seed=1)
    picture = env.render()
    assert picture.ndim == 3 and picture.shape[2] == 3 and picture.dtype == np.uint8 and picture.std() > 0


# ---------------------------------------------------------------------- version 0.1

def test_old_setting_names_still_open():
    old = pb.parse_conf_string("--robots classname=DifferentialDriveRobot, numberOfRobots=3\n"
                               "--population size=10, SAMPLES=4\n--rl worlds=8")
    assert old["--robots"].int("num_robots") == 3 and old["--population"].int("episodes") == 4
    assert old["--rl"].int("num_envs") == old["--rl"].int("worlds") == 8
    text = old.to_conf()
    assert "num_robots=3" in text and "episodes=4" in text and "num_envs=8" in text and "numberOfRobots" not in text
    assert all(new not in OLD_KEYS for new in OLD_KEYS.values())


def test_a_setting_under_both_names_keeps_the_first():
    assert pb.Args("num_robots=2,numberofrobots=5").int("num_robots") == 2
    args = pb.Args("numberofrobots=5")
    args.set("num_robots", 7)
    assert str(args).count("7") == 1 and args.int("numberofrobots") == 7


@pytest.mark.parametrize("name, instead", [("evolve", "train"), ("train_rl", "train"), ("post_evaluate", "evaluate")])
def test_removed_functions_name_their_replacement(name, instead):
    with pytest.raises(AttributeError, match=rf"Use {instead}\("):
        getattr(pb, name)


@pytest.mark.parametrize("old, new", [("E", "num_envs"), ("N", "num_robots"), ("P", "num_prey")])
def test_old_world_sizes_name_their_replacement(old, new):
    with pytest.raises(AttributeError, match=new):
        getattr(pb.make_simulator(small_experiment()).world, old)


def test_component_with_old_method_names_is_refused():
    from pybotevolver.evolution.evaluation import EvaluationFunction
    with pytest.raises(TypeError, match="fitness"):
        class Old(EvaluationFunction):
            def get_fitness(self):
                return 0
