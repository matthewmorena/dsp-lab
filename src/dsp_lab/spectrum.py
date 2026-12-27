"""One-sided spectral and harmonic analysis utilities."""

import math
from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from dsp_lab._validation import _validate_positive_integer, _validate_signal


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


def _periodic_hann(num_samples: int) -> NDArray[np.float64]:
    """Generate a periodic Hann window in double precision."""
    if num_samples < 2:
        raise ValueError("Hann window requires at least two samples")

    n = np.arange(num_samples, dtype=np.float64)

    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / num_samples)


def compute_spectrum(
    signal: NDArray,
    *,
    sample_rate: int,
    window: Literal["rectangular", "hann"] = "rectangular",
) -> Spectrum:
    """Compute an unnormalized one-sided FFT independently per channel.

    The specified analysis window is applied before the transform.
    The returned Spectrum retains the complex coefficients and metadata.
    """
    samples = _validate_signal(signal)
    rate = _validate_spectral_sample_rate(sample_rate)
    count = samples.shape[-1]

    if not isinstance(window, str):
        raise TypeError("window must be a string")

    if window not in ("rectangular", "hann"):
        raise ValueError("window must be 'rectangular' or 'hann'")

    if window == "hann":
        weights = _periodic_hann(count)
        window_sum = float(np.sum(weights))

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            samples = samples * weights
    else:
        window_sum = float(count)

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        coefficients = np.fft.rfft(
            samples,
            axis=-1,
            norm="backward",
        )

    if not np.all(np.isfinite(coefficients)):
        raise FloatingPointError("FFT produced nonfinite coefficients")

    return Spectrum(
        coefficients=coefficients,
        sample_rate=rate,
        num_samples=count,
        window=window,
        window_sum=window_sum,
    )


def amplitude_spectrum(spectrum: Spectrum) -> NDArray[np.float64]:
    """Return normalized one-sided linear amplitude measurements.

    DC and even-length Nyquist bins use the full window sum.
    Other positive-frequency bins use half the window sum.
    """
    if not isinstance(spectrum, Spectrum):
        raise TypeError("spectrum must be a Spectrum")

    coefficients = spectrum.coefficients
    divisor = np.full(
        coefficients.shape[-1],
        spectrum.window_sum / 2.0,
        dtype=np.float64,
    )
    divisor[0] = spectrum.window_sum

    if spectrum.num_samples % 2 == 0:
        divisor[-1] = spectrum.window_sum

    with np.errstate(
        over="raise",
        invalid="raise",
        divide="raise",
        under="ignore",
    ):
        real = coefficients.real / divisor
        imag = coefficients.imag / divisor

        result = np.hypot(real, imag)

    return result


def _resolve_fundamental_bin(
    spectrum: Spectrum,
    fundamental_frequency: object,
) -> int:
    """Resolve a positive, bin-aligned fundamental frequency."""
    if isinstance(fundamental_frequency, (bool, np.bool_)) or not isinstance(
        fundamental_frequency, Real
    ):
        raise TypeError("fundamental_frequency must be a real number")

    try:
        frequency = float(fundamental_frequency)
    except OverflowError as exc:
        raise FloatingPointError("fundamental_frequency exceeds float64 range") from exc

    if math.isinf(frequency) and fundamental_frequency != frequency:
        raise FloatingPointError("fundamental_frequency exceeds float64 range")

    if not math.isfinite(frequency):
        raise ValueError("fundamental_frequency must be finite")

    if not 0.0 < frequency < spectrum.sample_rate / 2:
        raise ValueError("fundamental_frequency must be strictly between zero and Nyquist")

    position = (frequency / spectrum.sample_rate) * spectrum.num_samples
    bin_index = round(position)
    tolerance = 8.0 * np.finfo(np.float64).eps * max(1.0, abs(position))

    if bin_index < 1 or abs(position - bin_index) > tolerance:
        raise ValueError("fundamental_frequency must align with a positive FFT bin")

    return bin_index


def harmonic_amplitudes(
    spectrum: Spectrum,
    *,
    fundamental_frequency: float,
    max_harmonic: int,
) -> NDArray[np.float64]:
    """Measure normalized amplitudes at bin-aligned harmonic frequencies.

    The fundamental is harmonic order one. All requested orders
    must lie strictly below Nyquist. Only rectangular spectra
    are supported.
    """
    if not isinstance(spectrum, Spectrum):
        raise TypeError("spectrum must be a Spectrum")

    if spectrum.window != "rectangular":
        raise ValueError("harmonic measurements require a rectangular window")

    count = _validate_positive_integer(max_harmonic, name="max_harmonic")
    fundamental_bin = _resolve_fundamental_bin(spectrum, fundamental_frequency)

    if 2 * count * fundamental_bin >= spectrum.num_samples:
        raise ValueError("all requested harmonics must lie strictly below Nyquist")

    indices = fundamental_bin * np.arange(1, count + 1, dtype=np.intp)

    return amplitude_spectrum(spectrum)[..., indices]
