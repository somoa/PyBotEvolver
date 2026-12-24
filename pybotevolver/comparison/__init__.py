"""Compare training methods fairly: repeat each one with several seeds, test every result on the same
new layouts, and get the charts, tables and statistics for a report. See ``docs/comparison.md``."""
from .results import Results  # noqa: F401
from .study import compare, load_comparison  # noqa: F401
