"""Deep reinforcement learning for PyBotEvolver robots (``pip install "pybotevolver[rl]"``).

* :class:`RobotSimulation` - batched multi-agent engine over an experiment (NumPy only).
* :class:`RobotEnv` - one world, a ``gymnasium.Env``.
* :class:`RobotVectorEnv` - many worlds side by side, a ``gymnasium.vector.VectorEnv``.
* :class:`RobotVecEnv` - Stable-Baselines3 vectorized environment (worlds x robots).
* :class:`RobotParallelEnv` - PettingZoo ``ParallelEnv`` (one agent per robot).
* :class:`MultiGroupPPO` - trains several robot groups at once (heterogeneous swarms).

:func:`pybotevolver.train` trains an experiment that has an ``--rl`` section.

Importing this package also registers the tasks of :mod:`pybotevolver.rl.tasks` with Gymnasium, if it is installed:
``gym.make("pybotevolver/Phototaxis-v0")``. See ``docs/rl.md``.
"""
from .core import RobotSimulation, rl_config  # noqa: F401

_LAZY = {
    "RobotVecEnv": ".vec_env",
    "RobotEnv": ".env",
    "RobotVectorEnv": ".env",
    "RobotParallelEnv": ".env",
    "MultiGroupPPO": ".ppo",
    "ActorCritic": ".ppo",
    "load_actor_critic": ".ppo",
    "save_actor_critic": ".ppo",
    "RewardFunction": ".rewards",
    "FitnessReward": ".rewards",
}

try:
    from .tasks import register_envs
except ImportError:         # no Gymnasium: RobotSimulation works without it
    pass
else:
    register_envs()

__all__ = ["RobotSimulation", "rl_config"] + list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(name)
