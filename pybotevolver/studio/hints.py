"""What to try after an error. Each hint has a ``text`` and perhaps the ``code`` of the whole cell with the change made."""
from __future__ import annotations

import builtins
import difflib
import re
from typing import Any, Dict, List, Optional

WALLS = '"WallRaySensor", range=1, numbersensors=8, angle=45'
IMPORTS = {"np": "import numpy as np", "plt": "import matplotlib.pyplot as plt",
           **{n: f"from pybotevolver import {n}" for n in ("load_config", "parse_conf_string", "make_simulator")},
           **{n: f"from pybotevolver.studio import {n}" for n in ("watch", "train", "evaluate", "curves", "by_hand", "with_fitness", "with_sensor")}}


def hint(text: str, code: Optional[str] = None) -> Dict[str, Any]:
    return dict(text=text, code=code)


def on_line(source: str, line: Optional[int], pattern: str, new: str) -> Optional[str]:
    """The source with the first match of ``pattern`` on that line replaced, or None if there is none."""
    lines = source.split("\n")
    if not line or line > len(lines):
        return None
    lines[line - 1], n = re.subn(pattern, lambda m: new, lines[line - 1], count=1)
    return "\n".join(lines) if n else None


def with_import(source: str, name: str) -> str:
    """The source with ``name`` imported, in a line of its module if there is one."""
    line = IMPORTS[name]
    if line.startswith("from pybotevolver.studio "):
        m = re.search(r"^from pybotevolver\.studio import ([\w, ]+)$", source, re.M)
        if m:
            names = sorted({x.strip() for x in m[1].split(",")} | {name})
            return source[:m.start()] + "from pybotevolver.studio import " + ", ".join(names) + source[m.end():]
    at = re.search(r"^(import|from) ", source, re.M)
    return source[:at.start()] + line + "\n" + source[at.start():] if at else f"{line}\n\n{source}"


def close(name: str, known, n: int = 2) -> List[str]:
    return difflib.get_close_matches(name, [k for k in known if not k.startswith("_")], n, 0.75)


def add_walls(source: str, line: Optional[int], name: str) -> Optional[str]:
    """The cell of a program, with a wall sensor for its robots and ``me.sense("walls")``."""
    code = on_line(source, line, rf"""(["']){re.escape(name)}\1""", '"walls"')
    if code is None or "with_sensor" in code:
        return None
    code, n = re.subn(r"\bby_hand\(\s*([A-Za-z_]\w*)\s*,", rf"by_hand(with_sensor(\1, {WALLS}),", code)
    return with_import(code, "with_sensor") if n else None


def suggest(e: BaseException, source: str, line: Optional[int], space: Dict[str, Any]) -> List[Dict[str, Any]]:
    out, text = [], str(e)
    if hasattr(e, "sensor"):                   # me.sense with a sensor that the robot does not have
        name, has = e.sensor
        usable = [x for x in has if x not in ("carrying", "speed")]
        near = close(name.lower(), has, 1)
        if near:
            usable = near
        elif name in ("infrared", "walls"):
            code = add_walls(source, line, name)
            if code:
                out.append(hint("Give the robots a sensor that sees the walls.", code))
            usable = [x for x in usable if x == "robots"]
        for x in usable:
            code = on_line(source, line, rf"""(["']){re.escape(name)}\1""", f'"{x}"')
            out.append(hint(f'Use the sensor "{x}", which these robots have.', code))
        if not near:
            out.append(hint("Or choose a robot or a task with that sensor, with the Experiment tool."))
    elif isinstance(e, NameError) and getattr(e, "name", None):
        name = e.name
        if set(name) == {"_"}:
            out.append(hint("Fill in the blanks: put your own numbers or names where it says ___."))
        elif name in IMPORTS:
            out.append(hint(f"Import {name} first.", with_import(source, name)))
        else:
            for x in close(name, [*space, *IMPORTS, *dir(builtins)]):
                code = on_line(source, line, rf"\b{re.escape(name)}\b", x)
                out.append(hint(f"Did you mean {x}?", with_import(code, x) if code and x in IMPORTS and x not in space else code))
    elif isinstance(e, AttributeError) and getattr(e, "name", None) and getattr(e, "obj", None) is not None:
        for x in close(e.name, dir(e.obj)):
            out.append(hint(f"Did you mean .{x}?", on_line(source, line, rf"\.{re.escape(e.name)}\b", f".{x}")))
    elif isinstance(e, ModuleNotFoundError) and e.name:
        out.append(hint(f"{e.name} is not installed. Stop the Studio, install it in the same Python environment, for example with "
                        f"“pip install {e.name}” or “uv pip install {e.name}”, and start the Studio again."))
    elif isinstance(e, (ValueError, IndexError)) and re.search(r"\(\d+,0(,\d+)?\)|axis \d with size 0", text):
        out.append(hint("Something you use is not in this world: a light, a nest or food. The Help tab shows what your experiment has."))
    return out[:4]
