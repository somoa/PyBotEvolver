"""PyBotEvolver: a vectorised Python port of JBotEvolver.

Typical use::

    import pybotevolver as pb

    experiment = pb.load_config("examples/forage.conf")     # or pb.Experiment(robot=..., environment=...)
    result = pb.train(experiment)
    print(result.evaluate(episodes=100).mean())

The parts of an experiment are here too, such as ``pb.Thymio2`` or ``pb.Aggregation``: see
:mod:`pybotevolver.components`.
"""
from .config import Args, Config, config_from_dict, load_config, parse_conf_string  # noqa: F401
from .components import Experiment  # noqa: F401
from .training import TrainingResult, train  # noqa: F401
from .experiment import behaviour_map, best_genome, evaluate, evolved_networks, make_simulator  # noqa: F401
from .experiment import failure_test, plot_failures, with_failures  # noqa: F401
from .comparison import compare, load_comparison  # noqa: F401
from .registry import register  # noqa: F401

__version__ = "0.2.0"

__all__ = ["Args", "Config", "Experiment", "TrainingResult", "behaviour_map", "best_genome", "compare", "config_from_dict",
           "evaluate", "evolved_networks", "failure_test", "load_comparison", "load_config", "make_simulator",
           "parse_conf_string", "plot_failures", "register", "train", "with_failures"]

_REPLACED = {
    "evolve": "train(experiment). It returns a result with best_genome, population, evaluate() and save()",
    "post_evaluate": "evaluate(experiment, genome, episodes=100)",
    "train_rl": "train(experiment)",
}


def __getattr__(name: str):
    if name in _REPLACED:
        raise AttributeError(f"pybotevolver.{name} is gone since version 0.2. Use {_REPLACED[name]}")
    if not name.startswith("_"):
        from .components import find
        found = find(name)
        if found is not None:
            return found
    raise AttributeError(f"module 'pybotevolver' has no attribute {name!r}")


def __dir__():
    from .components import names
    return sorted({*globals(), *names()})
