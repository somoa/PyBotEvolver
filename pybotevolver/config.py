"""Configuration handling.

Reads the legacy JBotEvolver ``.conf`` format (``--section key=value,key=(nested)``)
as well as YAML/dict configurations, and exposes them through :class:`Args`, a
case-insensitive, ordered, recursively nested mapping that mirrors the Java
``simulation.util.Arguments`` class.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple, Union

Value = Union[str, "Args"]


def _split_top_level(s: str) -> List[Tuple[str, str]]:
    """Split ``a=1,b=(c=2,d=3),e`` into [(a,1),(b,c=2,d=3),(e,'')] honouring parentheses."""
    items: List[Tuple[str, str]] = []
    key: List[str] = []
    val: List[str] = []
    in_value = False
    level = 0
    for ch in s:
        if ch == "(":
            if level > 0 and in_value:
                val.append(ch)
            level += 1
        elif ch == ")":
            level -= 1
            if level > 0 and in_value:
                val.append(ch)
        elif ch == "=" and level == 0:
            if not key:
                raise ValueError(f"Argument starts with '=': {s!r}")
            in_value = True
        elif ch == "," and level == 0:
            if key:
                items.append(("".join(key), "".join(val)))
            key, val, in_value = [], [], False
        elif not in_value:
            key.append(ch)
        else:
            val.append(ch)
    if key:
        items.append(("".join(key), "".join(val)))
    return items


class Args:
    """Ordered, case-insensitive key/value store with lazily parsed nested values.

    Keys keep their original spelling for display, look-ups ignore case. Values are
    either raw strings or nested :class:`Args`. ``Args`` built from a plain value such
    as ``--random-seed 1`` keeps that raw string in :attr:`raw`.
    """

    def __init__(self, items: Optional[Union[str, Mapping[str, Any]]] = None):
        self._keys: List[str] = []
        self._values: Dict[str, Value] = {}
        self.raw: str = ""
        if items is None:
            return
        if isinstance(items, str):
            self.raw = items
            for k, v in _split_top_level(items):
                if k.lower() not in self._values:  # first definition wins (as in Java)
                    self._set(k, v)
        elif isinstance(items, Mapping):
            for k, v in items.items():
                self._set(str(k), _from_python(v))
            self.raw = self.to_string()
        else:
            raise TypeError(f"Cannot build Args from {type(items)}")

    # -- mapping interface -------------------------------------------------------------
    def _set(self, key: str, value: Value) -> None:
        lk = key.lower()
        if lk not in self._values:
            self._keys.append(key)
        else:
            # keep the original spelling position
            pass
        self._values[lk] = value

    def __contains__(self, key: str) -> bool:
        return key.lower() in self._values

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)

    def keys(self) -> List[str]:
        return list(self._keys)

    def items(self) -> List[Tuple[str, Value]]:
        return [(k, self._values[k.lower()]) for k in self._keys]

    def set(self, key: str, value: Any) -> "Args":
        self._set(key, _from_python(value))
        self.raw = self.to_string()
        return self

    def remove(self, key: str) -> None:
        lk = key.lower()
        if lk in self._values:
            del self._values[lk]
            self._keys = [k for k in self._keys if k.lower() != lk]
            self.raw = self.to_string()

    def copy(self) -> "Args":
        return copy.deepcopy(self)

    # -- typed getters -----------------------------------------------------------------
    def get(self, key: str, default: Any = None) -> Any:
        v = self._values.get(key.lower())
        if v is None:
            return default
        return v

    def str(self, key: str, default: Optional[str] = None) -> Optional[str]:
        v = self._values.get(key.lower())
        if v is None:
            return default
        return v.to_string() if isinstance(v, Args) else v

    def float(self, key: str, default: Optional[float] = None) -> float:
        v = self.str(key)
        if v is None or v == "":
            return default  # type: ignore[return-value]
        return float(v)

    def int(self, key: str, default: Optional[int] = None) -> int:
        v = self.str(key)
        if v is None or v == "":
            return default  # type: ignore[return-value]
        try:
            return int(v)
        except ValueError:          # 10.0 or 1e6
            return int(float(v))

    def bool(self, key: str, default: bool = False) -> bool:
        v = self.str(key)
        if v is None or v == "":
            return default
        return v.strip().lower() in ("1", "true", "yes", "on")

    def flag_is_false(self, key: str) -> bool:
        v = self.str(key)
        return v is not None and v.strip().lower() in ("0", "false", "no", "off")

    def floats(self, key: str) -> Optional[List[float]]:
        v = self.str(key)
        if not v:
            return None
        return [float(x) for x in v.split(",") if x.strip()]

    def sub(self, key: str) -> Optional["Args"]:
        """Return the nested Args stored under ``key`` (parsing it if it is a string)."""
        lk = key.lower()
        v = self._values.get(lk)
        if v is None:
            return None
        if isinstance(v, Args):
            return v
        parsed = Args(v)
        self._values[lk] = parsed
        return parsed

    def classname(self) -> Optional[str]:
        return self.str("classname")

    # -- serialisation -----------------------------------------------------------------
    def to_string(self) -> str:
        if not self._keys:
            return self.raw
        parts = []
        for k in self._keys:
            v = self._values[k.lower()]
            if isinstance(v, Args):
                parts.append(f"{k}=({v.to_string()})")
            elif v == "":
                parts.append(k)
            elif _needs_parens(v):
                parts.append(f"{k}=({v})")
            else:
                parts.append(f"{k}={v}")
        return ",".join(parts)

    def pretty(self, indent: int = 1) -> str:
        """Multi-line representation in the style of the Java ``beautifyString``."""
        tab = "\t"
        lines = []
        for i, k in enumerate(self._keys):
            v = self._values[k.lower()]
            if isinstance(v, str) and "=" in v:
                v = Args(v)
            sep = "," if i < len(self._keys) - 1 else ""
            if isinstance(v, Args) and len(v):
                lines.append(f"{tab * indent}{k}=(")
                lines.append(v.pretty(indent + 1))
                lines.append(f"{tab * indent}){sep}")
            elif isinstance(v, Args):
                lines.append(f"{tab * indent}{k}=({v.to_string()}){sep}")
            elif v == "":
                lines.append(f"{tab * indent}{k}{sep}")
            elif isinstance(v, str) and _needs_parens(v):
                lines.append(f"{tab * indent}{k}=({v}){sep}")
            else:
                lines.append(f"{tab * indent}{k}={v}{sep}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k in self._keys:
            v = self._values[k.lower()]
            if isinstance(v, str) and "=" in v:
                v = Args(v)
            out[k] = v.to_dict() if isinstance(v, Args) else v
        return out

    def __repr__(self) -> str:
        return f"Args({self.to_string()!r})"

    def __getstate__(self):
        return {"s": self.to_string(), "raw": self.raw}

    def __setstate__(self, state):
        self.__init__(state["s"] if state["s"] else None)
        if not self._keys:
            self.raw = state["raw"]


def _needs_parens(v: str) -> bool:
    return any(c in v for c in ",=()")


def _from_python(v: Any) -> Value:
    if isinstance(v, Args):
        return v
    if isinstance(v, Mapping):
        return Args(v)
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    if v is None:
        return ""
    return str(v)


class Config:
    """The full set of ``--section`` arguments of an experiment."""

    def __init__(self, sections: Optional[Dict[str, Args]] = None, source: Optional[str] = None):
        self.sections: Dict[str, Args] = {}
        self.source = source
        for k, v in (sections or {}).items():
            self[k] = v

    @staticmethod
    def _norm(key: str) -> str:
        key = key.strip().lower()
        return key if key.startswith("--") else "--" + key

    def __getitem__(self, key: str) -> Args:
        return self.sections[self._norm(key)]

    def __setitem__(self, key: str, value: Union[Args, str, Mapping]) -> None:
        if isinstance(value, str):
            # as in .conf files, whitespace is not significant, except in the name of the output folder
            value = value.strip() if self._norm(key) == "--output" else "".join(value.split())
        if not isinstance(value, Args):
            value = Args(value) if not isinstance(value, (int, float)) else Args(str(value))
        self.sections[self._norm(key)] = value

    def __contains__(self, key: str) -> bool:
        return self._norm(key) in self.sections

    def get(self, key: str, default: Optional[Args] = None) -> Optional[Args]:
        return self.sections.get(self._norm(key), default)

    def value(self, key: str, default: Optional[str] = None) -> Optional[str]:
        a = self.get(key)
        if a is None:
            return default
        return a.raw or a.to_string()

    @property
    def random_seed(self) -> int:
        return int(self.value("random-seed", "0"))

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    def to_dict(self) -> Dict[str, Any]:
        """Plain nested dict in the YAML layout (section names without dashes, numbers as numbers)."""
        def scalar(v: str) -> Any:
            if v == "":
                return 1  # a bare flag
            for cast in (int, float):
                try:
                    return cast(v)
                except ValueError:
                    pass
            if "," in v:
                parts = [scalar(x) for x in v.split(",") if x.strip()]
                if all(isinstance(x, (int, float)) for x in parts):
                    return parts
            return v

        def convert(d: Dict[str, Any]) -> Dict[str, Any]:
            return {k: convert(v) if isinstance(v, dict) else scalar(v) for k, v in d.items()}

        out: Dict[str, Any] = {}
        for k, a in self.sections.items():
            name = k.lstrip("-")
            d = a.to_dict()
            if len(d) == 1 and list(d.values())[0] == "" and "=" not in a.raw:
                out[name] = scalar(list(d.keys())[0])  # plain value such as --output runs/x
            elif len(d) > 1 and all(v == "" for v in d.values()):
                out[name] = list(d)                    # list of names such as --plugins a.py,b.py
            else:
                out[name] = convert(d)
        return out

    def to_conf(self) -> str:
        out = []
        for k, v in self.sections.items():
            out.append(k)
            if len(v) and not (len(v) == 1 and v.items()[0][1] == ""):
                out.append(v.pretty(1))
            else:
                out.append("\t" + (v.raw or v.to_string()))
        return "\n".join(out) + "\n"

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_conf())

    def __repr__(self) -> str:
        return f"Config({list(self.sections)})"


# ---------------------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------------------

def _strip_comments(text: str) -> str:
    lines = []
    for line in text.splitlines():
        idx = line.find("#")
        if idx >= 0:
            line = line[:idx]
        lines.append(line)
    return "\n".join(lines)


def parse_conf_string(text: str, source: Optional[str] = None) -> Config:
    """Parse the legacy JBotEvolver configuration format."""
    text = _strip_comments(text)
    tokens: List[str] = []
    # tokenise on whitespace at parenthesis level 0; whitespace inside () is dropped
    cur: List[str] = []
    level = 0
    for ch in text:
        if ch == "(":
            level += 1
        elif ch == ")":
            level -= 1
        if ch.isspace():
            if level == 0:
                if cur:
                    tokens.append("".join(cur))
                    cur = []
            continue
        cur.append(ch)
    if cur:
        tokens.append("".join(cur))

    # group tokens: every "--key" starts a section, the following tokens form its value
    sections: Dict[str, Args] = {}
    order: List[Tuple[str, List[str]]] = []
    for tok in tokens:
        if tok.startswith("--"):
            order.append((tok.lower(), []))
        elif not order:
            raise ValueError(f"Expected a --section, found {tok!r}")
        else:
            order[-1][1].append(tok)
    for key, parts in order:
        if not parts:
            raise ValueError(f"{key} misses an argument")
    order = [(k, (" " if k == "--output" else "").join(p)) for k, p in order]  # type: ignore[misc]

    for key, val in order:
        val = val.replace(",)", ")").rstrip(",")
        if val.startswith("+") and key in sections:
            val = val[1:] + "," + sections[key].to_string()
        elif val.startswith("+"):
            val = val[1:]
        sections[key] = Args(val)
    return Config(sections, source)


def load_config(path: str, extra: Optional[str] = None) -> Config:
    """Load a ``.conf``, ``.yaml``/``.yml`` or ``.json`` configuration file."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".yaml", ".yml", ".json"):
        with open(path) as f:
            if ext == ".json":
                import json
                data = json.load(f)
            else:
                import yaml  # type: ignore
                data = yaml.safe_load(f)
        cfg = config_from_dict(data, source=path)
    else:
        with open(path) as f:
            text = f.read()
        if extra:
            text += "\n" + extra
        cfg = parse_conf_string(text, source=path)
        extra = None
    if extra:  # apply legacy-syntax overrides (including '+key=value' merges) to YAML/JSON configs
        cfg = parse_conf_string(cfg.to_conf() + "\n" + extra, source=path)
    return cfg


def config_from_dict(data: Mapping[str, Any], source: Optional[str] = None) -> Config:
    cfg = Config(source=source)
    for k, v in data.items():
        if isinstance(v, Mapping):
            cfg[k] = Args(v)
        else:
            a = Args()
            a.raw = str(_from_python(v))
            cfg[k] = a
    return cfg
