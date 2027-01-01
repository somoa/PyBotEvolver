"""The Examples tab: short examples of how to do one thing, each a file in ``examples/short/``.

An example is a Python file in cells, as Jupyter and most editors read them. Lines at the top say what it is::

    # title: Remember something
    # about: One sentence for the list.
    # group: program                       one of GROUPS
    # start: {"task": "light"}             the experiment that it starts from, see pybotevolver.web.tasks.clean_setup
    # needs: light, wheels                 what another experiment must have to be used instead, see lab.abilities

    # %% [markdown]
    # Text, with a # in front of every line.
    # %%
    code(experiment)

The experiment is not in the file: its cell is written by the Experiment tool and comes before the first code. To add an
example, add a file. The tests run every one of them.
"""
from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any, Dict, List

from . import tools
from .files import FileError, new_cell

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples", "short")
GROUPS = {"program": ("Program a robot", "Building blocks for your own rules."),
          "simulator": ("Use the simulator", "Change the world, take its steps and look inside."),
          "training": ("Train and test", "Get more out of evolution, and find out whether it worked."),
          "extend": ("Extend it", "Add your own score, sensor, world, robot, network or evolution.")}


def read(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        head, *parts = re.split(r"^# %%", f.read(), flags=re.M)
    about = dict(re.findall(r"^# (\w+): (.*)$", head, flags=re.M))
    cells = []
    for part in parts:
        kind, text = part.split("\n", 1)
        if "[markdown]" in kind:
            cells.append(new_cell("markdown", re.sub(r"^# ?", "", text.strip(), flags=re.M)))
        else:
            cells.append(new_cell("code", text.strip()))
    start = next(k for k, c in enumerate(cells) if c["cell_type"] == "code")
    cells.insert(start, _experiment(json.loads(about["start"])))
    return dict(id=os.path.basename(path)[:-3], title=about["title"], about=about["about"], group=about["group"],
                needs=[x.strip() for x in about.get("needs", "").split(",") if x.strip()], cells=cells, start=start)


def _experiment(setup: Dict[str, Any]) -> Dict[str, Any]:
    """The cell that the Experiment tool would write. Its form can be opened again."""
    values = tools.clean(tools.tool("experiment"), dict(name="experiment", setup=dict(method="evolution", **setup)))
    made = tools.write("experiment", values)
    cell = new_cell("code", made["code"])
    cell["metadata"]["studio"] = dict(tool="experiment", values=values, makes=made["makes"], code=made["code"], has=made.get("has"))
    return cell


@lru_cache(maxsize=1)
def examples() -> List[Dict[str, Any]]:
    return [read(os.path.join(FOLDER, f)) for f in sorted(os.listdir(FOLDER)) if f.endswith(".py")]


def catalogue() -> Dict[str, Any]:
    return dict(groups=[dict(id=k, title=t, about=a) for k, (t, a) in GROUPS.items()], items=examples())


def find(key: Any) -> Dict[str, Any]:
    for x in examples():
        if x["id"] == key:
            return x
    raise FileError("There is no such example", 404)
