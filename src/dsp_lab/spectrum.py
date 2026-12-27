"""One-sided spectral and harmonic analysis utilities."""

import numpy as np
from numpy.typing import NDArray

from dsp_lab._validation import _validate_positive_integer


def _validate_spectral_sample_rate(sample_rate: object) -> int:
    """Validate a sample rate representable in double precision."""
    rate = _validate_positive_integer(sample_rate, name="sample_rate")

    try:
        float(rate)
    except OverflowError as exc:
        raise FloatingPointError("sample_rate exceeds float64 range") from exc

    return rate


def frequency_axis(
    *,
    sample_rate: int,
    num_samples: int,
) -> NDArray[np.float64]:
    """Generate nonnegative FFT frequency coordinates in Hertz.

    Returns N // 2 + 1 bins, with spacing sample_rate / N.
    The final bin is Nyquist only when N is even.
    """
    rate = _validate_spectral_sample_rate(sample_rate)
    count = _validate_positive_integer(num_samples, name="num_samples")

    bin_spacing = rate / count
    bin_count = count // 2 + 1

    return np.arange(bin_count, dtype=np.float64) * bin_spacing
