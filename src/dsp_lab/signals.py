"""Deterministic audio signal generation utilities."""

import math
from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray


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
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral):
        raise TypeError("sample_rate must be an integer")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if (duration is None) == (num_samples is None):
        raise ValueError("exactly one of duration or num_samples must be provided")

    if num_samples is not None:
        if isinstance(num_samples, bool) or not isinstance(num_samples, Integral):
            raise TypeError("num_samples must be an integer")

        if num_samples <= 0:
            raise ValueError("num_samples must be positive")

        return int(num_samples)

    if isinstance(duration, bool) or not isinstance(duration, Real):
        raise TypeError("duration must be a real number")

    duration = float(duration)

    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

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
    """
    count = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
        num_samples=num_samples,
    )

    return np.arange(count, dtype=np.float64) / int(sample_rate)
