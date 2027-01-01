"""Visualization utilities for audio DSP experimentation."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray

from dsp_lab._validation import _validate_signal
from dsp_lab.signals import time_axis


def _resolve_axes(ax: Axes | None) -> Axes:
    """Return the supplied axes or create a new figure and axes."""
    if ax is None:
        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes or None")

    return ax


def plot_waveform(
    signal: NDArray,
    *,
    sample_rate: int,
    ax: Axes | None = None,
) -> Axes:
    """Plot signed signal samples against time coordinates.

    Parameters
    ----------
    signal : ndarray
        Real floating-point signal with time along the last axis.
    sample_rate : int
        Sampling frequency in Hertz.
    ax : Axes or None, optional
        Existing axes on which to plot. If None, a new figure
        and axes are created.

    Returns
    -------
    Axes
        The axes containing the waveform traces.

    Notes
    -----
    Channels are plotted independently without normalization,
    clipping, mixing, or downsampling.
    """
    samples = _validate_signal(signal)

    num_samples = samples.shape[-1]
    times = time_axis(
        sample_rate=sample_rate,
        num_samples=num_samples,
    )

    channels = np.atleast_2d(samples)
    num_channels = channels.shape[0]

    ax = _resolve_axes(ax)

    marker = "o" if num_samples == 1 else None

    for index, channel in enumerate(channels, start=1):
        label = f"Channel {index}" if num_channels > 1 else None

        ax.plot(times, channel, label=label, marker=marker)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (linear)")

    if num_channels > 1:
        ax.legend()

    return ax
