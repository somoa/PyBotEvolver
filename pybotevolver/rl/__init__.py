"""Deep reinforcement learning for PyBotEvolver robots (``pip install "pybotevolver[rl]"``).

* :class:`RobotSimulation` - batched multi-agent engine over an experiment (NumPy only).
* :class:`RobotVecEnv` - Stable-Baselines3 vectorized environment (worlds x robots).
* :class:`RobotEnv` - single-world ``gymnasium.Env``.
* :class:`RobotParallelEnv` - PettingZoo ``ParallelEnv`` (one agent per robot).
* :class:`MultiGroupPPO` - trains several robot groups at once (heterogeneous swarms).
* :func:`train_rl` - train from an experiment file's ``--rl`` section.

See ``docs/rl.md``.
"""
from .core import RobotSimulation, rl_config  # noqa: F401

_LAZY = {
    "RobotVecEnv": ".vec_env",
    "RobotEnv": ".env",
    "RobotParallelEnv": ".env",
    "MultiGroupPPO": ".ppo",
    "ActorCritic": ".ppo",
    "load_actor_critic": ".ppo",
    "save_actor_critic": ".ppo",
    "train_rl": ".train",
    "RewardFunction": ".rewards",
    "FitnessReward": ".rewards",
}

__all__ = ["RobotSimulation", "rl_config"] + list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(name)
