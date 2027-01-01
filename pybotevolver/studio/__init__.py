"""The PyBotEvolver Swarm Studio: a notebook in the browser for programming robot swarms
(``pybotevolver studio``, see docs/studio.md).

Code in a notebook uses these functions, which also work in a plain script or in Jupyter::

    from pybotevolver.studio import watch, train, evaluate, curves, by_hand, with_fitness, with_sensor

* :mod:`.lab` - those functions.
* :mod:`.record` - simulates one trial and records what the page draws.
* :mod:`.tools` - the forms of the page that write code.
* :mod:`.api` - what the Help tab lists.
* :mod:`.hints` - what to try after an error.
* :mod:`.library` - the Examples tab: the files in ``examples/short/``.
* :mod:`.coach` - questions, hints and patterns for someone who writes a robot program.
* :mod:`.links` - what the cells make and need from each other.
* :mod:`.kernel` - the process that runs the code of one notebook.
* :mod:`.files` - notebooks on disk, as ordinary ``.ipynb`` files.
* :mod:`.server` - the HTTP server (standard library only) and the page in ``static/``.
"""
from .lab import by_hand, curves, evaluate, train, watch, with_fitness, with_sensor  # noqa: F401

__all__ = ["watch", "train", "evaluate", "curves", "by_hand", "with_fitness", "with_sensor"]
