"""Notebooks on disk: ordinary ``.ipynb`` files (nbformat 4.5), so Jupyter and Colab open them too."""
from __future__ import annotations

import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional

EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")
MAX_NAME = 80


class FileError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def clean_name(name: Any) -> str:
    """A safe file name without ``.ipynb``."""
    name = re.sub(r"\.ipynb$", "", str(name or "").strip())
    name = re.sub(r'[\s\x00-\x1f/\\:*?"<>|]+', " ", name).strip(" .")[:MAX_NAME].strip()
    if not name:
        raise FileError("A notebook needs a name")
    return name


def new_cell(kind: str, source: str = "") -> Dict[str, Any]:
    cell: Dict[str, Any] = dict(cell_type=kind, id=uuid.uuid4().hex[:8], metadata={}, source=source)
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def _text(x) -> str:
    return "".join(x) if isinstance(x, list) else str(x or "")


def tidy(notebook: Any) -> Dict[str, Any]:
    """A valid notebook with text as strings and an id for every cell, from any nbformat 4 file."""
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise FileError("This is not a notebook that the Swarm Studio can read")
    cells, ids = [], set()
    for c in notebook["cells"]:
        if not isinstance(c, dict):
            raise FileError("This is not a notebook that the Swarm Studio can read")
        kind = c.get("cell_type") if c.get("cell_type") in ("code", "markdown", "raw") else "raw"
        cid = str(c.get("id") or "")
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cid) or cid in ids:
            cid = uuid.uuid4().hex[:8]
        ids.add(cid)
        cell = dict(cell_type=kind, id=cid, metadata=c.get("metadata") or {}, source=_text(c.get("source")))
        if kind == "code":
            outputs = []
            for o in c.get("outputs") or []:
                o = dict(o)
                if "text" in o:
                    o["text"] = _text(o["text"])
                if "data" in o:
                    o["data"] = {k: v if k.endswith("json") else _text(v) for k, v in o["data"].items()}
                outputs.append(o)
            cell.update(execution_count=c.get("execution_count"), outputs=outputs)
        cells.append(cell)
    meta = dict(notebook.get("metadata") or {})
    meta.setdefault("kernelspec", dict(display_name="Python 3", language="python", name="python3"))
    meta.setdefault("language_info", dict(name="python"))
    return dict(cells=cells, metadata=meta, nbformat=4, nbformat_minor=5)


def script(notebook: Dict[str, Any]) -> str:
    """The notebook as a Python file, with the text as comments."""
    parts = []
    for c in tidy(notebook)["cells"]:
        if c["cell_type"] == "code":
            lines = [("# " + x if re.match(r"\s*[!%]", x) else x) for x in c["source"].rstrip().split("\n")]
            parts.append("# %%\n" + "\n".join(lines))
        else:
            parts.append("# %% [markdown]\n" + "\n".join(("# " + x).rstrip() for x in c["source"].rstrip().split("\n")))
    return "\n\n".join(parts) + "\n"


def examples() -> List[Dict[str, str]]:
    out = []
    for f in sorted(os.listdir(EXAMPLES)):
        if f.endswith(".ipynb"):
            with open(os.path.join(EXAMPLES, f), encoding="utf-8") as h:
                about = json.load(h)["metadata"].get("studio", {})
            out.append(dict(id=f[:-6], name=about["name"], about=about["about"]))
    return out


class Folder:
    """The notebooks of one folder."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        os.makedirs(self.path, exist_ok=True)

    def file(self, name: str, must_exist: bool = True) -> str:
        if clean_name(name) != name:
            raise FileError("There is no such notebook", 404)
        path = os.path.join(self.path, name + ".ipynb")
        if must_exist and not os.path.isfile(path):
            raise FileError("There is no such notebook", 404)
        return path

    def list(self) -> List[Dict[str, Any]]:
        out = []
        for f in os.listdir(self.path):
            path = os.path.join(self.path, f)
            if f.endswith(".ipynb") and not f.startswith(".") and os.path.isfile(path) and _is_clean(f[:-6]):
                out.append(dict(name=f[:-6], modified=os.path.getmtime(path)))
        return sorted(out, key=lambda x: -x["modified"])

    def free_name(self, name: str) -> str:
        name = clean_name(name)
        stem, k = name, 1
        while os.path.exists(os.path.join(self.path, name + ".ipynb")):
            k += 1
            name = f"{stem} {k}"
        return name

    def version(self, name: str) -> str:
        return str(os.stat(self.file(name)).st_mtime_ns)

    def read(self, name: str) -> Dict[str, Any]:
        with open(self.file(name), encoding="utf-8") as f:
            try:
                return tidy(json.load(f))
            except ValueError:
                raise FileError("This file is damaged: it is not a notebook")

    def write(self, name: str, notebook: Any, version: Optional[str] = None) -> str:
        """Save, and return the new version. With ``version``, refuse if the file has changed since then."""
        path = self.file(name, must_exist=version is not None)
        if version is not None and version != self.version(name):
            raise FileError("This notebook was changed somewhere else, in another window or program", 409)
        text = json.dumps(tidy(notebook), ensure_ascii=False, indent=1)
        temporary = os.path.join(self.path, f".{uuid.uuid4().hex}.tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(temporary, path)
        return self.version(name)

    def create(self, name: Optional[str] = None, example: Optional[str] = None) -> str:
        if example is not None:
            found = {e["id"]: e for e in examples()}.get(example)
            if found is None:
                raise FileError("There is no such example", 404)
            with open(os.path.join(EXAMPLES, example + ".ipynb"), encoding="utf-8") as f:
                notebook, name = json.load(f), name or found["name"]
            notebook["metadata"].pop("studio", None)
        else:
            notebook = dict(cells=[new_cell("code")])
        name = self.free_name(name or "Untitled")
        self.write(name, notebook)
        return name

    def rename(self, name: str, new: str) -> str:
        path, new = self.file(name), clean_name(new)
        if new == name:
            return name
        if os.path.exists(os.path.join(self.path, new + ".ipynb")) and new.lower() != name.lower():
            raise FileError("There is already a notebook with that name", 409)
        os.rename(path, os.path.join(self.path, new + ".ipynb"))
        return new

    def delete(self, name: str) -> None:
        os.remove(self.file(name))


def _is_clean(name: str) -> bool:
    try:
        return clean_name(name) == name
    except FileError:
        return False
