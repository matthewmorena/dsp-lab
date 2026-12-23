# Signal Measurement API

The `dsp_lab.metrics` module provides fundamental time-domain signal measurements and element-wise amplitude level conversions for offline audio DSP experimentation and validation.

```python
import numpy as np

from dsp_lab.metrics import (
    amplitude_to_db,
    crest_factor,
    db_to_amplitude,
    dc_offset,
    mean_square,
    peak_amplitude,
    rms_amplitude,
    signal_energy,
)
```

See [Measurement Conventions](../measurement_conventions.md) for mathematical definitions, numerical stability policies, and the measurement contract, and [Signal Conventions](../signal_conventions.md) for the underlying signal representation.

## Shared conventions

### Signal measurements

The six signal measurement functions accept finite NumPy arrays with dtype `float32` or `float64`. All sensitive arithmetic is performed in double precision. In the shapes below, `N` is the number of samples and `C` is the number of channels.

| Input shape | Interpretation | Return value |
| --- | --- | --- |
| `(N,)` | Mono signal | Python `float` |
| `(1, N)` | Explicit single-channel buffer | `float64` array of shape `(1,)` |
| `(C, N)` | Multichannel buffer | `float64` array of shape `(C,)` |

- Time is always the last axis, and all dimensions must have positive lengths.
- Measurements operate independently per channel. No sample rate, implicit channel aggregation, clipping, normalization, or DC removal is applied.
- Read-only, non-contiguous, and non-native-byte-order floating-point arrays are supported.
- Inputs are not mutated.
- Unsupported input types or dtypes, including masked arrays, raise `TypeError`. Invalid shapes, empty arrays, and nonfinite samples raise `ValueError`.
- An overflowing final measurement raises `FloatingPointError`. Underflow to a subnormal value or zero is permitted. An overflow in any channel fails the entire call.
- Silent channels have zero peak, DC offset, energy, mean square, and RMS, but their crest factor is undefined (`NaN`).

Measurements target practical audio DSP parameter ranges. Numerical range safeguards do not imply exact or arbitrary-precision arithmetic.

### Level conversions

The two conversion functions accept real numeric scalars or numeric NumPy arrays of any dimensionality.

- Scalar inputs return Python floats.
- Integer and floating-point arrays return `float64` arrays with their original shapes, including empty and zero-dimensional arrays.
- Boolean, complex, object, masked, and other unsupported inputs raise `TypeError`. No implicit PCM conversion is performed.
- NaN and positive infinity are rejected with `ValueError`. Negative infinity is accepted only by `db_to_amplitude()`.
- Numeric conversion beyond the range of float64 or a final overflowing result raises `FloatingPointError`. Underflow is permitted.
- Both use a unity amplitude reference, and neither mutates input data.

## `peak_amplitude()`

```python
peak_amplitude(
    signal: NDArray,
) -> float | NDArray[np.float64]
```

Return the maximum absolute sample amplitude for each channel:

```text
peak = max(abs(x[n]))
```

The result is nonnegative and uses the same linear amplitude convention as the input. This measures sample peak, not reconstructed or intersample true peak.

```python
x = np.array([0.25, -0.75, 0.5])
peak_amplitude(x)
# 0.75
```

## `dc_offset()`

```python
dc_offset(
    signal: NDArray,
) -> float | NDArray[np.float64]
```

Return the signed arithmetic mean of samples in each channel:

```text
dc = sum(x[n]) / N
```

This measures the mean over the supplied observation interval. An incomplete period of an unbiased waveform can have a nonzero sample mean. A peak-scaled fallback is used when the direct mean encounters intermediate overflow.

```python
x = np.array([0.25, -0.25, 0.5, 0.5])
dc_offset(x)
# 0.25
```

## `signal_energy()`

```python
signal_energy(
    signal: NDArray,
) -> float | NDArray[np.float64]
```

Return the discrete sum of squared sample amplitudes for each channel:

```text
energy = sum(x[n] ** 2)
```

Energy depends on the number of samples and is not normalized by sample count or sample rate. It is not physical energy in joules.

```python
x = np.array([0.5, -0.5, 0.0, 0.0])
signal_energy(x)
# 0.5
```

## `mean_square()`

```python
mean_square(
    signal: NDArray,
) -> float | NDArray[np.float64]
```

Return the mean of squared sample amplitudes for each channel:

```text
mean_square = sum(x[n] ** 2) / N
```

Mean square describes average squared amplitude over the supplied observation interval. Unlike total energy, it is unchanged when a signal is repeated without modifying its sample values.

```python
x = np.array([0.5, -0.5, 0.0, 0.0])
mean_square(x)
# 0.125
```

## `rms_amplitude()`

```python
rms_amplitude(
    signal: NDArray,
) -> float | NDArray[np.float64]
```

Return the root mean square amplitude for each channel:

```text
rms = sqrt(sum(x[n] ** 2) / N)
```

The result is a nonnegative linear amplitude and includes DC content. RMS is computed from peak-scaled samples rather than by calling `mean_square()`, so a representable RMS result can be calculated even when the unscaled mean square would overflow or underflow.

```python
x = np.array([0.5, -0.5, 0.0, 0.0])
rms_amplitude(x)
# Approximately 0.353553
```

## `crest_factor()`

```python
crest_factor(
    signal: NDArray,
    *,
    unit: Literal["linear", "db"] = "linear",
) -> float | NDArray[np.float64]
```

Return the ratio of sample peak amplitude to RMS amplitude for each channel:

```text
crest_linear = peak / rms
crest_db = 20 * log10(crest_linear)
```

| Parameter | Description |
| --- | --- |
| `signal` | Audio array following the shared measurement input contract. |
| `unit` | Keyword-only, case-sensitive output unit. Must be `"linear"` (default) or `"db"`. |

The linear ratio is dimensionless and at least one in exact arithmetic for any nonzero signal. The decibel representation is at least zero in exact arithmetic. Crest factor is invariant under nonzero uniform gain.

Internally, peak-scaled samples are used to avoid an unstable division by an underflowed RMS amplitude. Silent channels return NaN in either unit without a divide-by-zero warning. Other channels remain valid.

Non-string unit arguments raise `TypeError`; unsupported strings raise `ValueError`.

```python
x = np.array([1.0, 0.0, 0.0, 0.0])
crest_factor(x)
# 2.0

crest_factor(x, unit="db")
# Approximately 6.0206

crest_factor(np.zeros(4))
# nan
```

Crest factor describes the relationship between peaks and RMS, not perceived loudness, sound quality, or all aspects of musical dynamics.

## `amplitude_to_db()`

```python
amplitude_to_db(
    amplitude: Real | NDArray,
) -> float | NDArray[np.float64]
```

Convert finite linear amplitude values to decibels relative to unity:

```text
level_db = 20 * log10(abs(amplitude))
```

Negative amplitudes are converted using their absolute magnitude. Zero, including signed zero, returns negative infinity. No arbitrary decibel floor or calibration offset is applied.

```python
amplitude_to_db(1.0)
# 0.0

amplitude_to_db(-0.5)
# Approximately -6.0206

amplitude_to_db(np.array([1.0, 0.5, 0.0]))
# Approximately array([0.0, -6.0206, -inf])
```

When used with digital full-scale-normalized amplitudes, these levels are expressed in dBFS. When used with ratios, they describe relative level differences in dB.

## `db_to_amplitude()`

```python
db_to_amplitude(
    level_db: Real | NDArray,
) -> float | NDArray[np.float64]
```

Convert decibel levels relative to unity into nonnegative linear amplitude magnitudes:

```text
amplitude_magnitude = 10 ** (level_db / 20)
```

Negative infinity returns zero. This operation does not recover the sign of an original amplitude.

```python
db_to_amplitude(0.0)
# 1.0

db_to_amplitude(-20.0)
# Approximately 0.1

db_to_amplitude(np.array([0.0, -20.0, -np.inf]))
# Approximately array([1.0, 0.1, 0.0])
```

## Multichannel measurements

A two-dimensional audio buffer is interpreted as channels-first. Measurements preserve channel order and return one value per channel, including for a buffer with exactly one explicit channel.

```python
stereo = np.array(
    [
        [1.0, -1.0, 1.0, -1.0],
        [0.5, 0.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)

peak_amplitude(stereo)
# array([1.0, 0.5])

rms_amplitude(stereo)
# array([1.0, 0.25])

crest_factor(stereo)
# array([1.0, 2.0])

amplitude_to_db(rms_amplitude(stereo))
# Approximately array([0.0, -12.0412])
```

Any channel aggregation must be explicit. For example, the maximum of the channel peaks gives the sample peak across all channels:

```python
global_peak = np.max(peak_amplitude(stereo))
# 1.0
```

## Comparing processed signals

Use multiple measurements together to describe a transformation instead of relying on a single metric:

```python
from dsp_lab.signals import sine

original = sine(
    frequency=1000.0,
    sample_rate=48000,
    duration=0.1,
    amplitude=0.5,
)

peak = peak_amplitude(original)
drive = 2.0
processed = peak * np.tanh(drive * original / peak) / np.tanh(drive)

rms_change_db = amplitude_to_db(
    rms_amplitude(processed) / rms_amplitude(original)
)
crest_change_db = (
    crest_factor(processed, unit="db")
    - crest_factor(original, unit="db")
)
```

The example produces approximately +1.42 dB of RMS level change and -1.42 dB of crest factor change at the same sample peak amplitude. It uses a controlled NumPy waveshaping expression and a nonzero input, not a built-in saturation processor or a general-purpose peak-matching API.

The ratios used here are defined because the original signal is nonsilent. Callers should handle silence explicitly in arbitrary comparisons. A lower crest factor or higher RMS level alone cannot establish increased perceived loudness or preserved musical dynamics.
