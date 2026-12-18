"""Deterministic audio signal generation utilities."""

import math
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray


def _validate_finite_real(value: Real, *, name: str) -> float:
    """Validate and convert a finite real-valued parameter."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")

    result = float(value)

    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")

    return result


def _resolve_num_samples(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
) -> int:
    """Resolve a strictly positive sample count.

    Exactly one of duration or num_samples must be provided.
    Duration-based lengths are rounded to the nearest sample
    using Python's ties-to-even rounding convention.
    """
    if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(sample_rate, Integral):
        raise TypeError("sample_rate must be an integer")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if (duration is None) == (num_samples is None):
        raise ValueError("exactly one of duration or num_samples must be provided")

    if num_samples is not None:
        if isinstance(num_samples, (bool, np.bool_)) or not isinstance(num_samples, Integral):
            raise TypeError("num_samples must be an integer")

        if num_samples <= 0:
            raise ValueError("num_samples must be positive")

        return int(num_samples)

    duration = _validate_finite_real(duration, name="duration")

    if duration <= 0.0:
        raise ValueError("duration must be positive")

    sample_count = duration * int(sample_rate)

    if not math.isfinite(sample_count):
        raise ValueError("duration and sample_rate produce a nonfinite sample count")

    resolved_num_samples = round(sample_count)

    if resolved_num_samples <= 0:
        raise ValueError("duration must resolve to at least one sample")

    return resolved_num_samples


def time_axis(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
) -> NDArray[np.float64]:
    """Generate discrete-time sample coordinates in seconds.

    The time axis begins at zero and contains equally spaced
    samples with an interval of 1 / sample_rate.

    Exactly one of duration or num_samples must be provided.
    Duration-based lengths are rounded to the nearest sample
    using ties-to-even rounding.

    Parameters
    ----------
    sample_rate : int
        Sampling frequency in Hz.
    duration : float, optional
        Requested duration in seconds.
    num_samples : int, optional
        Explicit number of samples.

    Returns
    -------
    NDArray[np.float64]
        One-dimensional array of sample timestamps in seconds.

    Notes
    -----
    For a resolved sample count N, the represented time
    interval is [0, N / sample_rate). The final endpoint
    is excluded.
    """
    count = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
        num_samples=num_samples,
    )

    return np.arange(count, dtype=np.float64) / int(sample_rate)


def sine(
    frequency: float,
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> NDArray[np.float64]:
    """Generate a discrete-time sinusoidal signal.

    Exactly one of duration or num_samples must be provided.
    The frequency must be strictly between zero and the
    Nyquist frequency.

    Parameters
    ----------
    frequency : float
        Sinusoidal frequency in Hz.
    sample_rate : int
        Sampling frequency in Hz.
    duration : float, optional
        Requested duration in seconds.
    num_samples : int, optional
        Explicit number of samples.
    amplitude : float, default=1.0
        Nonnegative theoretical peak amplitude. Values above
        nominal digital full scale are permitted.
    phase : float, default=0.0
        Initial phase in radians.

    Returns
    -------
    NDArray[np.float64]
        One-dimensional sinusoidal signal.

    Notes
    -----
    The maximum absolute sampled amplitude may be smaller
    than the specified amplitude due to discrete-time sampling.
    """
    count = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
        num_samples=num_samples,
    )

    frequency = _validate_finite_real(frequency, name="frequency")
    amplitude = _validate_finite_real(amplitude, name="amplitude")
    phase = _validate_finite_real(phase, name="phase")

    nyquist = int(sample_rate) / 2.0

    if not 0.0 < frequency < nyquist:
        raise ValueError("frequency must be strictly between zero and the Nyquist frequency")

    if amplitude < 0.0:
        raise ValueError("amplitude must be nonnegative")

    t = time_axis(
        sample_rate=sample_rate,
        num_samples=count,
    )

    return amplitude * np.sin(2.0 * np.pi * frequency * t + phase)


def silence(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
) -> NDArray[np.float64]:
    """Generate a zero-valued discrete-time signal.

    Exactly one of duration or num_samples must be provided.

    Parameters
    ----------
    sample_rate : int
        Sampling frequency in Hz.
    duration : float, optional
        Requested duration in seconds.
    num_samples : int, optional
        Explicit number of samples.

    Returns
    -------
    NDArray[np.float64]
        One-dimensional zero-valued signal.

    Notes
    -----
    The sample rate is required even when an explicit sample
    count is provided, for consistency with other generators.
    """
    count = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
        num_samples=num_samples,
    )

    return np.zeros(count, dtype=np.float64)


def impulse(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
    sample_index: int = 0,
    amplitude: float = 1.0,
) -> NDArray[np.float64]:
    """Generate a scaled discrete-time impulse.

    Exactly one of duration or num_samples must be provided.

    Parameters
    ----------
    sample_rate : int
        Sampling frequency in Hz.
    duration : float, optional
        Requested duration in seconds.
    num_samples : int, optional
        Explicit number of samples.
    sample_index : int, default=0
        Zero-based position of the impulse. Must be less than
        the resolved sample count and greater than or equal
        to zero.
    amplitude : float, default=1.0
        Signed amplitude of the impulse.

    Returns
    -------
    NDArray[np.float64]
        One-dimensional signal with the specified amplitude
        at sample_index and zero at every other sample.

    Raises
    ------
    TypeError
        If a parameter has an unsupported type.
    ValueError
        If the sample rate, signal length, sample index,
        or amplitude is invalid.
    """
    count = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
        num_samples=num_samples,
    )

    if isinstance(sample_index, (bool, np.bool_)) or not isinstance(sample_index, Integral):
        raise TypeError("sample_index must be an integer")

    sample_index = int(sample_index)

    if not 0 <= sample_index < count:
        raise ValueError("sample_index must be within the signal bounds")

    amplitude = _validate_finite_real(amplitude, name="amplitude")

    result = np.zeros(count, dtype=np.float64)
    result[sample_index] = amplitude

    return result
