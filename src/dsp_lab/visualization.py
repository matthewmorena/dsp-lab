"""Visualization utilities for audio DSP experimentation."""

from matplotlib import pyplot as plt
from matplotlib.axes import Axes


def _resolve_axes(ax: Axes | None) -> Axes:
    """Return the supplied axes or create a new figure and axes."""
    if ax is None:
        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes or None")

    return ax
