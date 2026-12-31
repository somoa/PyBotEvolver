# title: Change an experiment in code
# about: Copy it, read its settings and change them.
# group: simulator
# start: {"task": "light"}
# needs: wheels, !fly

# %% [markdown]
# ## Change an experiment in code
# An experiment is a set of sections, such as `--robots` and `--environment`, with settings in each. **Show code** on the experiment shows them all.
# `.copy()` keeps the first one as it is, so that you can compare the two.

# %%
print("robots:", experiment["--robots"].int("numberofrobots"))
print("arena:", experiment["--environment"].float("width"), "metres wide")

bigger = experiment.copy()
bigger["--robots"].set("numberofrobots", 12)
bigger["--environment"].set("width", 6)
bigger["--environment"].set("height", 6)
bigger["--environment"].set("steps", 600)        # a step lasts 0.1 s, so this is a minute

# %%
from pybotevolver.studio import watch

watch(bigger)

# %%
print(bigger.to_conf())          # all of it as text
bigger.save("bigger.conf")       # and as a file, for the command line: pybotevolver evolve bigger.conf

# %% [markdown]
# **Change it**
# - Read the settings of `--environment` in the text above and change another one.
# - A name that is spelled wrong changes nothing and gives no error. How would you notice?

