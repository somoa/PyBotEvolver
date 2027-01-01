# title: Use your parts outside the notebook
# about: Put a class in a file, so that every experiment and the command line can use it.
# group: extend
# start: {"task": "light", "training": {"population": 20, "generations": 5, "samples": 2}}
# needs: wheels, evolution, !fly

# %% [markdown]
# ## Use your parts outside the notebook
# A class in a notebook is gone when the notebook closes. Put it in a Python file and name that file in the experiment, under `--plugins`.
# The class then works everywhere: here, in other notebooks, on the command line and in long trainings.
#
# This cell writes the file for you. You can also make it with any editor.

# %%
from pathlib import Path

Path("my_parts.py").write_text('''import numpy as np
from pybotevolver.evolution.evaluation import EvaluationFunction
from pybotevolver.registry import register


@register("evaluation")
class StayInTheMiddle(EvaluationFunction):
    """The part of the time that robots are within 1 metre of the middle."""

    def update(self, simulator):
        w = simulator.world
        near = np.linalg.norm(w.robot_pos, axis=-1) < 1
        self.fitness += near.mean(axis=-1) / w.steps
''')

# %%
from pybotevolver.studio import train

with_plugin = experiment.copy()
with_plugin["--plugins"] = str(Path("my_parts.py").resolve())       # the file with your classes
with_plugin["--evaluation"] = "classname=StayInTheMiddle"
with_plugin.save("middle.conf")

in_the_middle = train(with_plugin)

# %% [markdown]
# On the command line the same experiment runs with `pybotevolver evolve middle.conf`.
#
# **Change it**
# - Put the parts of two examples in one file.
# - After a change in the file, start Python again: it reads a file only once.

