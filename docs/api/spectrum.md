# Spectral Analysis API

The `dsp_lab.spectrum` module provides one-sided frequency coordinates, complex FFT results, normalized amplitude spectra, and bin-aligned harmonic measurements for offline audio DSP experimentation and validation.

```python
import numpy as np

from dsp_lab.spectrum import (
    Spectrum,
    amplitude_spectrum,
    compute_spectrum,
    frequency_axis,
    harmonic_amplitudes,
)
```

See [Spectral Conventions](../spectral_conventions.md) for mathematical definitions, normalization, numerical stability, and harmonic alignment. The underlying signal representation and amplitude conventions are defined in [Signal Conventions](../signal_conventions.md) and [Measurement Conventions](../measurement_conventions.md).

## Shared conventions

Spectral analysis accepts finite NumPy arrays with dtype `float32` or `float64` and performs calculations in double precision.

Let `N` be the observation length, `C` the number of channels, `K = N // 2 + 1` the number of retained frequency bins, and `H` the requested maximum harmonic order.

| Input signal shape | Complex coefficients and linear amplitudes | Harmonic amplitudes |
| --- | --- | --- |
| `(N,)` | `(K,)` | `(H,)` |
| `(1, N)` | `(1, K)` | `(1, H)` |
| `(C, N)` | `(C, K)` | `(C, H)` |

- The last axis represents time on input and frequency or harmonic order on output. Each channel is analyzed independently.
- The shared frequency axis has shape `(K,)`, regardless of the number of channels.
- All input dimensions must be positive. Read-only, non-contiguous, and non-native-byte-order floating-point arrays are supported.
- The sample rate must be a positive integer in Hertz that can be converted to a finite double-precision value. Boolean values are not valid numeric parameters.
- Complex coefficients use dtype `complex128`; frequency coordinates, amplitude spectra, and harmonic amplitudes use dtype `float64`.
- Input arrays are not mutated. Finite samples outside nominal full scale are permitted.
- No implicit zero-padding, clipping, DC removal, channel aggregation, or input level normalization occurs.
- Unsupported types or dtypes, including masked arrays, raise `TypeError`. Invalid parameter values, unsupported window strings, invalid shapes, empty arrays, and nonfinite samples raise `ValueError`.
- Numeric conversion overflow, nonfinite FFT coefficients, and overflowing required spectral outputs raise `FloatingPointError`. Underflow and floating-point rounding are permitted. An overflow in any channel fails the operation.

Raw unnormalized FFT coefficients may overflow for unusually large finite signals, even when an ideally normalized amplitude would be representable. The numerical safeguards do not guarantee recovery from internal FFT overflow or exact relative accuracy at extreme floating-point ranges.

## `frequency_axis()`

```python
frequency_axis(
    *,
    sample_rate: int,
    num_samples: int,
) -> NDArray[np.float64]
```

Return the nonnegative FFT frequency coordinates in Hertz for an observation of the given length.

```text
K = N // 2 + 1
bin_spacing = sample_rate / N
frequency[k] = k * bin_spacing
```

| Parameter | Description |
| --- | --- |
| `sample_rate` | Required sample rate in Hertz; positive integral value. |
| `num_samples` | Required original observation length; positive integral value. |

The result is a one-dimensional `float64` array of shape `(K,)`. The first bin is DC. The last bin represents Nyquist for even `N` and lies strictly below Nyquist for odd `N`. A one-sample observation contains only DC.

```python
frequency_axis(sample_rate=8, num_samples=4)
# array([0., 2., 4.])

frequency_axis(sample_rate=8, num_samples=5)
# array([0., 1.6, 3.2])
```

The bin spacing describes the FFT grid, not a guarantee of the ability to distinguish closely spaced components.

## `Spectrum`

A structured result returned by `compute_spectrum()`, retaining the unnormalized complex coefficients and the metadata required to interpret them.

| Field | Type | Description |
| --- | --- | --- |
| `coefficients` | `NDArray[np.complex128]` | One-sided, unnormalized complex FFT coefficients. |
| `sample_rate` | `int` | Original sample rate in Hertz. |
| `num_samples` | `int` | Original observation length. |
| `window` | `Literal["rectangular", "hann"]` | Analysis window applied before the transform. |
| `window_sum` | `float` | Actual double-precision sum of the applied window. |

Derived properties:

| Property | Return value |
| --- | --- |
| `frequencies` | A newly generated `float64` frequency axis of shape `(K,)`. |
| `bin_spacing` | Python float, equal to `sample_rate / num_samples` in Hertz. |
| `coherent_gain` | Python float, equal to `window_sum / num_samples`. |

The frozen dataclass stores an independent, read-only coefficient array. Its data remains unchanged if the original signal is modified after analysis. The `frequencies` property returns a separate array, and editing that array does not affect the spectrum.

These safeguards discourage accidental changes, rather than providing absolute immutability. The dataclass does not implement generated field-wise equality; compare metadata and coefficient arrays explicitly for numerical validation.

Use `compute_spectrum()` to create valid instances. Arbitrary direct construction and deliberate modification of internal array flags are unsupported.

## `compute_spectrum()`

```python
compute_spectrum(
    signal: NDArray,
    *,
    sample_rate: int,
    window: Literal["rectangular", "hann"] = "rectangular",
) -> Spectrum
```

Compute the one-sided unnormalized forward DFT after applying the specified window independently to every channel.

| Parameter | Description |
| --- | --- |
| `signal` | Audio array following the shared signal input contract. |
| `sample_rate` | Required keyword-only sample rate in Hertz. |
| `window` | Case-sensitive window name: `"rectangular"` (default) or `"hann"`. |

The transform uses NumPy's real FFT along the last axis, with backward normalization (no scaling of the forward transform). The FFT length equals the original sample count.

### Supported windows

| Window | Minimum samples | Coherent gain in exact arithmetic |
| --- | ---: | ---: |
| Rectangular | 1 | 1.0 |
| Periodic Hann | 2 | 0.5 |

The rectangular window leaves the observation unweighted. It is appropriate for controlled, coherently sampled reference signals. The Hann window uses the periodic definition:

```text
w[n] = 0.5 - 0.5 * cos(2 * pi * n / N)
```

Hann windowing reduces distant leakage at the cost of a wider main lobe. Windowing does not change the observation length, and it does not guarantee accurate amplitude measurements for off-bin or overlapping components.

Non-string window arguments raise `TypeError`; unsupported window names or a one-sample Hann observation raise `ValueError`.

```python
x = np.array([1.0, 2.0, 3.0, 4.0])
spectrum = compute_spectrum(x, sample_rate=8)

spectrum.coefficients
# array([10.+0.j, -2.+2.j, -2.+0.j])

spectrum.frequencies
# array([0., 2., 4.])

spectrum.bin_spacing
# 2.0

spectrum.coherent_gain
# 1.0
```

Complex coefficients preserve the phase information of the windowed observation. Use `amplitude_spectrum()` rather than unscaled coefficient magnitudes when comparing linear amplitudes.

## `amplitude_spectrum()`

```python
amplitude_spectrum(
    spectrum: Spectrum,
) -> NDArray[np.float64]
```

Return nonnegative, normalized one-sided linear amplitudes from an existing spectrum.

For `W = spectrum.window_sum`, the normalization is:

```text
DC:                         abs(X[0]) / W
Ordinary positive bins:     2 * abs(X[k]) / W
Nyquist (even N only):      abs(X[N/2]) / W
```

The factor of two accounts for the omitted negative-frequency counterpart of an ordinary positive bin. For odd-length observations, the final bin receives the same factor of two as other positive bins.

The function scales the real and imaginary components before computing their magnitude to reduce unnecessary intermediate overflow. The result is a new array with the same shape as the original coefficients; the spectrum is unchanged.

Non-`Spectrum` arguments raise `TypeError`. Both supported windows are accepted.

```python
spectrum = compute_spectrum(np.array([1.0, 0.0, 0.0, 0.0]), sample_rate=8)
amplitude_spectrum(spectrum)
# array([0.25, 0.5, 0.25])
```

The normalized spectrum reports the peak amplitude of an isolated, bin-aligned sinusoid with a rectangular window. For a Hann window, this interpretation also requires that its positive- and negative-frequency window responses do not overlap at the measured bin. In general, leakage, short observations, and overlapping components affect these values.

This is not an RMS spectrum, power spectrum, power spectral density, or true-peak measurement. The sum of squared normalized amplitudes is not a general expression for time-domain energy.

### Decibel conversion

Use `amplitude_to_db()` from [Signal Measurement API](metrics.md) to convert the linear amplitudes to decibels relative to unity.

```python
from dsp_lab.metrics import amplitude_to_db

spectrum = compute_spectrum(np.full(8, 0.5), sample_rate=48000)
amplitude_to_db(amplitude_spectrum(spectrum))
# Approximately array([-6.0206, -inf, -inf, -inf, -inf])
```

Exact zero amplitudes map to negative infinity. Small nonzero coefficients are not implicitly removed or replaced by a decibel floor.

## `harmonic_amplitudes()`

```python
harmonic_amplitudes(
    spectrum: Spectrum,
    *,
    fundamental_frequency: float,
    max_harmonic: int,
) -> NDArray[np.float64]
```

Return normalized linear amplitudes at the harmonic bins of a known, bin-aligned fundamental.

| Parameter | Description |
| --- | --- |
| `spectrum` | A spectrum produced with the rectangular window. |
| `fundamental_frequency` | A finite, positive real frequency in Hertz, strictly below Nyquist and aligned with a positive FFT bin. |
| `max_harmonic` | Positive integral maximum harmonic order, inclusive. |

The first element along the last axis corresponds to harmonic order one (the fundamental). DC is excluded. The array contains exactly `max_harmonic` elements in increasing order along its last axis, even when only the fundamental is requested. Channel dimensions are preserved.

The alignment tolerance accounts only for double-precision arithmetic roundoff; it does not permit searching nearby peaks. Once the fundamental bin `k0` is established, harmonic indices are computed as integer multiples of that bin. The highest requested order must satisfy:

```text
2 * max_harmonic * k0 < num_samples
```

Off-bin frequencies, nonfinite or invalid frequencies, nonpositive harmonic counts, unsupported windows, and harmonic requests that reach or exceed Nyquist raise `ValueError`. Invalid input types raise `TypeError`. Requests are not silently rounded to a different component or truncated.

```python
from dsp_lab.signals import sine

x = sine(
    frequency=1000.0,
    sample_rate=48000,
    num_samples=4800,
    amplitude=0.5,
)
x += sine(
    frequency=3000.0,
    sample_rate=48000,
    num_samples=4800,
    amplitude=0.125,
)

spectrum = compute_spectrum(x, sample_rate=48000)
harmonics = harmonic_amplitudes(
    spectrum,
    fundamental_frequency=1000.0,
    max_harmonic=5,
)
# Approximately array([0.5, 0.0, 0.125, 0.0, 0.0])
```

The observation has 10 Hz bin spacing, so 1000 Hz is bin 100 and its third harmonic is bin 300. A zero fundamental amplitude is valid; the function does not divide by the fundamental.

Harmonic amplitudes report normalized linear amplitudes at selected bins, not harmonic ratios or THD. The function does not identify the origin of a component that falls in a selected bin, detect a fundamental automatically, or estimate the amplitude of arbitrary off-bin components.

## Windowed and multichannel analysis

```python
tone = sine(
    frequency=1000.0,
    sample_rate=48000,
    num_samples=4800,
    amplitude=0.5,
)
stereo = np.stack([tone, 0.5 * tone])

spectrum = compute_spectrum(
    stereo,
    sample_rate=48000,
    window="hann",
)
amplitudes = amplitude_spectrum(spectrum)

amplitudes.shape
# (2, 2401)

amplitudes[:, 100]
# Approximately array([0.5, 0.25])

spectrum.frequencies[100]
# 1000.0
```

The channels share the same frequency coordinates but retain independent complex coefficients and amplitudes. The periodic Hann correction recovers the amplitudes at bin 100 for these isolated, coherent sinusoids; neighboring bins also contain window-related spectral content.

## Comparing processed signals

Combine the time-domain measurements from `dsp_lab.metrics` with harmonic measurements to describe a controlled nonlinear transformation.

```python
from dsp_lab.metrics import crest_factor, peak_amplitude, rms_amplitude
from dsp_lab.signals import sine

original = sine(
    frequency=1000.0,
    sample_rate=48000,
    num_samples=4800,
    amplitude=0.5,
)

# Peak-matched illustrative waveshaping of a nonsilent sine wave.
peak = peak_amplitude(original)
drive = 2.0
processed = peak * np.tanh(drive * original / peak) / np.tanh(drive)

original_spectrum = compute_spectrum(original, sample_rate=48000)
processed_spectrum = compute_spectrum(processed, sample_rate=48000)

original_harmonics = harmonic_amplitudes(
    original_spectrum,
    fundamental_frequency=1000.0,
    max_harmonic=5,
)
processed_harmonics = harmonic_amplitudes(
    processed_spectrum,
    fundamental_frequency=1000.0,
    max_harmonic=5,
)

print(rms_amplitude(original), rms_amplitude(processed))
# Approximately 0.353553, 0.416120
print(crest_factor(original, unit="db"), crest_factor(processed, unit="db"))
# Approximately 3.010300, 1.595038

print(np.round(original_harmonics, 4))
# [0.5 0.  0.  0.  0. ]
print(np.round(processed_harmonics, 4))
# [0.5798 0.     0.0979 0.     0.0223]
```

At the same sample peak, the RMS increases from approximately 0.3536 to 0.4161 and crest factor decreases from approximately 3.01 dB to 1.60 dB. The processed signal exhibits predominantly odd harmonics, consistent with the odd-symmetric waveshaping function and the chosen input.

The expression is a controlled experiment using NumPy, not a built-in saturation processor. The measured discrete-time spectrum may include contributions from aliasing. The example does not establish that processing is alias-free, quantify perceived loudness, or demonstrate preservation of musical dynamics. Small numerical residue is rounded to zero for display, not by the spectral API.
