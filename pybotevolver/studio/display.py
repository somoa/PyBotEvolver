"""How results reach the page. The kernel sets the two hooks; elsewhere results print themselves."""
from __future__ import annotations

import itertools
from typing import Any, Callable, Optional

sink: Optional[Callable[[Any, str], None]] = None        # called with an object and the id of its place on the page
show_figures: Optional[Callable[[], None]] = None        # shows the open Matplotlib figures
_ids = itertools.count(1)


def shown(obj: Any) -> str:
    """A place on the page for ``obj``. The kernel does not draw it again when it is also the value of the cell."""
    obj._shown = f"d{next(_ids)}"
    return obj._shown


def publish(obj: Any, place: str) -> None:
    """Draw ``obj``, or draw it again if it has changed."""
    if sink is not None:
        sink(obj, place)
    elif getattr(obj, "state", None) != "training":
        print(obj, flush=True)
