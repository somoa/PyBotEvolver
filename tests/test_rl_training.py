import os

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from pybotevolver import make_simulator, load_config  # noqa: E402
from pybotevolver.rl.core import RobotSimulation  # noqa: E402
from test_rl import cfg, TWO_GROUPS  # noqa: E402



def test_gymnasium_env_passes_checker():
    from gymnasium.utils.env_checker import check_env
    from pybotevolver.rl import RobotEnv
    env = RobotEnv(cfg(n=2))
    assert env.observation_space.shape == (8,) and env.action_space.shape == (4,)
    check_env(env, skip_render_check=True)


def test_pettingzoo_env_passes_api_test():
    pz = pytest.importorskip("pettingzoo.test")
    from pybotevolver.rl import RobotParallelEnv
    env = RobotParallelEnv(cfg(n=4, controllers=TWO_GROUPS))
    assert env.possible_agents == ["seekers_0", "seekers_1", "avoiders_2", "avoiders_3"]
    pz.parallel_api_test(env, num_cycles=100)


def test_vec_env_with_sb3(tmp_path):
    from stable_baselines3 import PPO
    from pybotevolver.rl import RobotVecEnv
    env = RobotVecEnv(cfg(n=2, steps=20), worlds=4)
    assert env.num_envs == 8
    obs = env.reset()
    assert obs.shape == (8, 4)
    for t in range(20):
        obs, r, d, infos = env.step(np.zeros((8, 2)))
    assert d.all() and "terminal_observation" in infos[0] and infos[0]["TimeLimit.truncated"]
    model = PPO("MlpPolicy", env, n_steps=20, batch_size=80, n_epochs=1, seed=0)
    model.learn(320)
    assert model.num_timesteps >= 320


def test_train_rl_sb3_then_view_and_posteval(tmp_path):
    from pybotevolver.rl import train_rl
    from pybotevolver.experiment import post_evaluate
    c = cfg(n=1, steps=20)
    c["--rl"] = "algorithm=PPO, worlds=4, hidden=16, sb3=(n_steps=20, batch_size=40, n_epochs=1)"
    res = train_rl(c, output=str(tmp_path), timesteps=160, quiet=True)
    assert os.path.exists(tmp_path / "policies" / "all.zip")
    assert os.path.exists(tmp_path / "_rl.log")
    pc = load_config(res["config"])
    sim = make_simulator(pc, seeds=[0, 1])
    assert type(sim.controller).__name__ == "PolicyController"
    sim.run()
    f = post_evaluate(pc, np.zeros(0), samples=3, workers=1)
    assert f.shape == (3,)


def test_train_rl_multigroup_heterogeneous(tmp_path):
    from pybotevolver.rl import train_rl
    c = cfg(n=4, controllers=TWO_GROUPS, steps=20)
    c["--rl"] = "worlds=3, hidden=16, ppo=(n_steps=20, batch_size=60, n_epochs=2)"
    res = train_rl(c, output=str(tmp_path), timesteps=4 * 3 * 40, quiet=True)
    assert set(res["policies"]) == {"seekers", "avoiders"}
    pc = load_config(res["config"])
    sim = make_simulator(pc, seeds=[0])
    groups = {g.name: type(g.policy).__name__ for g in sim.controller.groups}
    assert groups == {"seekers": "TorchPolicy", "avoiders": "TorchPolicy"}
    assert np.allclose(sim.world.body_color[0, 0], (1, 0, 0))
    sim.run()


def test_train_rl_alternating(tmp_path):
    from pybotevolver.rl import train_rl
    c = cfg(n=4, controllers=TWO_GROUPS, steps=20)
    c["--rl"] = "trainer=alternating, rounds=2, worlds=2, hidden=16, sb3=(n_steps=20, batch_size=40, n_epochs=1)"
    res = train_rl(c, output=str(tmp_path), timesteps=4 * 160, quiet=True)
    assert set(res["policies"]) == {"seekers", "avoiders"}
    sim = make_simulator(load_config(res["config"]), seeds=[0])
    sim.run()


def test_mixed_trained_and_evolved_groups(tmp_path):
    # one group keeps an evolved network, the other one learns
    from pybotevolver.rl import train_rl
    c = cfg(n=2, steps=20, controllers="classname=PolicyController, groups=("
            "fixed=(robots=0, policy=(classname=NetworkPolicy, network=(classname=Perceptron), weights=0;1;0;0;0;0;0;1;0;0)),"
            "learner=(robots=1))")
    s = RobotSimulation(c, worlds=2)
    assert s.learn == ["learner"]
    c["--rl"] = "worlds=2, hidden=8, sb3=(n_steps=20, batch_size=40, n_epochs=1)"
    res = train_rl(c, output=str(tmp_path), timesteps=80, quiet=True)
    assert set(res["policies"]) == {"learner"}
