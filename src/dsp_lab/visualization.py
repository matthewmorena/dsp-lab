"""Visualization utilities for audio DSP experimentation."""

import math
from numbers import Real
from typing import Literal

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray

from dsp_lab._validation import _validate_signal
from dsp_lab.metrics import amplitude_to_db
from dsp_lab.signals import time_axis
from dsp_lab.spectrum import Spectrum, amplitude_spectrum


def _resolve_axes(ax: Axes | None) -> Axes:
    """Return the supplied axes or create a new figure and axes."""
    if ax is None:
        _, ax = plt.subplots()
    elif not isinstance(ax, Axes):
        raise TypeError("ax must be a Matplotlib Axes or None")

    return ax


def _plot_channel_traces(
    coordinates: NDArray[np.float64],
    values: NDArray[np.float64],
    *,
    ax: Axes,
) -> None:
    """Plot independent channels against shared coordinates."""
    channels = np.atleast_2d(values)
    num_channels = channels.shape[0]

    marker = "o" if coordinates.size == 1 else None

    for index, channel in enumerate(channels, start=1):
        label = f"Channel {index}" if num_channels > 1 else None

        ax.plot(
            coordinates,
            channel,
            label=label,
            marker=marker,
        )

    if num_channels > 1:
        ax.legend()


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

    times = time_axis(
        sample_rate=sample_rate,
        num_samples=samples.shape[-1],
    )

    ax = _resolve_axes(ax)

    _plot_channel_traces(times, samples, ax=ax)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (linear)")

    return ax


def _validate_db_floor(value: Real) -> float:
    """Validate and convert a finite decibel display floor."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("db_floor must be a real number")

    try:
        result = float(value)
    except OverflowError as exc:
        raise FloatingPointError("db_floor exceeds float64 range") from exc

    if math.isinf(result) and value != result:
        raise FloatingPointError("db_floor exceeds float64 range")

    if not math.isfinite(result):
        raise ValueError("db_floor must be finite")

    return result


def plot_amplitude_spectrum(
    spectrum: Spectrum,
    *,
    unit: Literal["linear", "db"] = "linear",
    db_floor: Real = -120.0,
    ax: Axes | None = None,
) -> Axes:
    """Plot normalized one-sided spectral amplitudes.

    Parameters
    ----------
    spectrum : Spectrum
        Existing spectral analysis result.
    unit : {"linear", "db"}, optional
        Display amplitudes in linear or decibel units.
    db_floor : real number, optional
        Minimum displayed decibel level. Applied only when
        unit is "db".
    ax : Axes or None, optional
        Existing axes on which to plot. If None, a new figure
        and axes are created.

    Returns
    -------
    Axes
        The axes containing the amplitude spectrum traces.

    Notes
    -----
    The decibel display floor affects only plotted values.
    The underlying spectral measurements are not modified.
    """
    if not isinstance(unit, str):
        raise TypeError("unit must be a string")

    if unit not in ("linear", "db"):
        raise ValueError("unit must be 'linear' or 'db'")

    floor = _validate_db_floor(db_floor)

    amplitudes = amplitude_spectrum(spectrum)
    frequencies = spectrum.frequencies

    if unit == "db":
        values = np.maximum(
            amplitude_to_db(amplitudes),
            floor,
        )
        ylabel = "Peak amplitude (dBFS)"
    else:
        values = amplitudes
        ylabel = "Peak amplitude (linear)"

    ax = _resolve_axes(ax)

    _plot_channel_traces(frequencies, values, ax=ax)

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(ylabel)

    return ax


def plot_transfer_function(
    input_amplitudes: NDArray,
    output_amplitudes: NDArray,
    *,
    ax: Axes | None = None,
) -> Axes:
    """Plot evaluated input and output amplitude pairs.

    Parameters
    ----------
    input_amplitudes : ndarray
        Strictly increasing, one-dimensional input amplitudes.
    output_amplitudes : ndarray
        Corresponding one-dimensional output amplitudes.
    ax : Axes or None, optional
        Existing axes on which to plot. If None, a new figure
        and axes are created.

    Returns
    -------
    Axes
        The axes containing the transfer curve.

    Notes
    -----
    Both arrays must contain at least two finite floating-point
    values and have matching shapes.
    """
    inputs = _validate_signal(input_amplitudes)
    outputs = _validate_signal(output_amplitudes)

    if inputs.ndim != 1 or outputs.ndim != 1:
        raise ValueError("Transfer coordinates must be one-dimensional")

    if inputs.shape != outputs.shape:
        raise ValueError("Transfer coordinates must have matching shapes")

    if inputs.size < 2:
        raise ValueError("Transfer coordinates must contain at least two points")

    if not np.all(inputs[1:] > inputs[:-1]):
        raise ValueError("Input amplitudes must be strictly increasing")

    ax = _resolve_axes(ax)

    ax.plot(inputs, outputs)

    ax.set_xlabel("Input amplitude (linear)")
    ax.set_ylabel("Output amplitude (linear)")

    return ax
