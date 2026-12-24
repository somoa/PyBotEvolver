"""PyBotEvolver: a vectorised Python port of JBotEvolver.

Typical use::

    from pybotevolver import load_config, evolve
    population = evolve(load_config("examples/forage.conf"))
"""
from .config import Args, Config, load_config, parse_conf_string, config_from_dict  # noqa: F401
from .experiment import evolve, best_genome, behaviour_map, evolved_networks, post_evaluate, make_simulator  # noqa: F401
from .experiment import failure_test, plot_failures, with_failures  # noqa: F401
from .comparison import compare, load_comparison  # noqa: F401

__version__ = "0.1.0"
