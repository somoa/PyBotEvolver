"""Matplotlib backend of the notebooks: ``plt.show()`` puts the figures on the page. ``MPLBACKEND`` names this module."""
from matplotlib.backend_bases import FigureManagerBase as FigureManager  # noqa: F401
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas  # noqa: F401

from . import display


def show(*args, **kwargs):
    if display.show_figures is not None:
        display.show_figures()
