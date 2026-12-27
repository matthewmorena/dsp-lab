"""One-sided spectral and harmonic analysis utilities."""

from dataclasses import dataclass
from typing import Literal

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


@dataclass(frozen=True, eq=False)
class Spectrum:
    """One-sided complex spectrum and its analysis metadata.

    Instances are produced by the spectral analysis implementation
    from already validated data. Coefficients are stored as an
    independent, read-only array.
    """

    coefficients: NDArray[np.complex128]
    sample_rate: int
    num_samples: int
    window: Literal["rectangular", "hann"]
    window_sum: float

    def __post_init__(self) -> None:
        coefficients = self.coefficients.copy()
        coefficients.setflags(write=False)
        object.__setattr__(self, "coefficients", coefficients)

    @property
    def frequencies(self) -> NDArray[np.float64]:
        """Return the one-sided frequency coordinates in Hertz."""
        return frequency_axis(
            sample_rate=self.sample_rate,
            num_samples=self.num_samples,
        )

    @property
    def bin_spacing(self) -> float:
        """Return the spacing between frequency bins in Hertz."""
        return self.sample_rate / self.num_samples

    @property
    def coherent_gain(self) -> float:
        """Return the arithmetic mean of the analysis window."""
        return self.window_sum / self.num_samples
