"""The PyBotEvolver Swarm Lab: a web app to train swarm controllers with evolution or deep
reinforcement learning and watch what they learned (``pybotevolver web``, see docs/web.md).

* :mod:`.tasks` - the tasks and their settings, and how they become an experiment.
* :mod:`.worker` - trains one run in its own process.
* :mod:`.runs` - queue of runs and their folders.
* :mod:`.replay` - simulates a controller and records what the page draws.
* :mod:`.server` - the HTTP server (standard library only) and the page in ``static/``.
"""
