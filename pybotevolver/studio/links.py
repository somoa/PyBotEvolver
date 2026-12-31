"""What the cells of a notebook make and need, read from their code without running it.

The page uses this to run the steps that a cell needs, to mark results that are out of date, and to show an
experiment as one line of text.
"""
from __future__ import annotations

import ast
import builtins
import symtable
from typing import Any, Dict, List, Optional, Set

from ..config import parse_conf_string
from ..web import tasks

# what a call says about its cell. The first that is found counts
STAGES = [("train", ("train", "by_hand")), ("test", ("evaluate", "curves")), ("watch", ("watch",)),
          ("setup", ("parse_conf_string", "load_config", "with_fitness", "with_sensor"))]
GOALS = {"PhototaxisEvaluationFunction": "find the light", "PhotophobiaEvaluationFunction": "avoid the light",
         "AggregationEvaluationFunction": "gather together", "CoverageEvaluationFunction": "spread out",
         "ForagingEvaluationFunction": "collect food", "Navigation3DEvaluationFunction": "cross the obstacles"}
ROBOTS = {r["classname"]: r["name"] for r in tasks.ROBOTS}
KNOWN = {*dir(builtins), "display", "_", "__name__"}


def _outside(table, top: bool = True) -> Set[str]:
    """The names that a piece of code takes from outside its functions."""
    out = {s.get_name() for s in table.get_symbols() if s.is_referenced() and (top or s.is_global())}
    for child in table.get_children():
        out |= _outside(child, False)
    return out


def _assigned(node) -> Set[str]:
    """The names that a statement gives a value to. Functions and comprehensions keep theirs to themselves."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return set()
    out = {node.id} if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store) else set()
    for child in ast.iter_child_nodes(node):
        out |= _assigned(child)
    return out


def _names(tree: ast.Module, code: str):
    """(makes, imports, needs) of a cell. A name that a later statement makes is still needed from another cell."""
    makes: Set[str] = set()
    imports: Set[str] = set()
    needs: Set[str] = set()
    late: Set[str] = set()                       # used in functions, which run after the whole cell is read
    for node in tree.body:
        table = symtable.symtable(ast.get_source_segment(code, node), "cell", "exec")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports |= {(a.asname or a.name).split(".")[0] for a in node.names if a.name != "*"}
            continue
        used, made = _outside(table), _assigned(node)
        used -= {n.id for c in ast.walk(node) if isinstance(c, ast.comprehension) for n in ast.walk(c.target) if isinstance(n, ast.Name)}
        if isinstance(node, ast.AugAssign):
            used |= {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        elif not isinstance(node, (ast.Assign, ast.AnnAssign)):
            used -= made                         # such as the variable of a loop
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            late |= used - makes
        else:
            needs |= used - makes
        makes |= made
    needs |= late - makes
    return makes - imports, imports, {n for n in needs - imports - KNOWN if not n.startswith("__")}


def _calls(tree: ast.Module) -> Set[str]:
    return {n.func.id if isinstance(n.func, ast.Name) else n.func.attr for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, (ast.Name, ast.Attribute))}


def describe(text: str) -> str:
    """An experiment file in a few words."""
    cfg = parse_conf_string(text)
    robots = cfg["--robots"]
    n, kind = robots.int("numberofrobots", 1), robots.classname() or "robots"
    out = [f"{n} × {ROBOTS.get(kind, kind)}"]
    goal = cfg.get("--evaluation")
    if goal is not None and goal.classname():
        out.append(GOALS.get(goal.classname(), goal.classname()))
    pop = cfg.get("--population")
    if cfg.get("--rl") is not None:
        out.append("deep RL")
    elif pop is not None:
        out.append(f"evolution with {pop.int('size', 0)} networks for {pop.int('generations', 0)} generations")
    return ", ".join(out)


def _summary(tree: ast.Module) -> Optional[str]:
    """For a cell that does nothing but write down one experiment."""
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or not isinstance(body[0].value, ast.Call):
        return None
    call = body[0].value
    if getattr(call.func, "id", "") != "parse_conf_string" or not call.args or not isinstance(call.args[0], ast.Constant):
        return None
    try:
        return describe(str(call.args[0].value))
    except Exception:                            # a mistake in the text: Python will explain it
        return None


def programs(tree: ast.Module) -> List[Dict[str, str]]:
    """The functions of a cell that the page can help with: programs of robots, scores and sensors."""
    given = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and len(n.args) > 1 and isinstance(n.args[1], ast.Name):
            kind = {"by_hand": "robot", "with_fitness": "score", "with_sensor": "sensor"}.get(n.func.id)
            if kind:
                given[n.args[1].id] = kind
    out = []
    for f in tree.body:
        if isinstance(f, ast.FunctionDef) and len(f.args.args) == 1:
            kind = given.get(f.name) or ("robot" if f.args.args[0].arg == "me" else None)
            if kind:
                out.append(dict(name=f.name, kind=kind))
    return out


def analyse(code: str) -> Dict[str, Any]:
    out: Dict[str, Any] = dict(makes=[], imports=[], needs=[], stage=None, summary=None, programs=[])
    from .kernel import shell_lines
    try:
        code = shell_lines(code)
        tree = ast.parse(code)
        makes, imports, needs = _names(tree, code)
    except (SyntaxError, ValueError, TypeError, RecursionError):      # half-written code
        return out
    calls = _calls(tree)
    return dict(makes=sorted(makes), imports=sorted(imports), needs=sorted(needs), summary=_summary(tree), programs=programs(tree),
                stage=next((s for s, names in STAGES if calls.intersection(names)), None))
