# Signal Generation API

The `dsp_lab.signals` module provides deterministic, discrete-time signal generation utilities for offline audio DSP experimentation and validation.

```python
from dsp_lab.signals import impulse, silence, sine, time_axis
```

See [Signal Conventions](../signal_conventions.md) for the shared signal representation and numerical contract.

## Shared conventions

All four functions return one-dimensional NumPy arrays with dtype `numpy.float64`.

- `sample_rate` is a required positive integer in Hertz.
- Exactly one of `duration` (seconds) or `num_samples` (integer samples) must be provided.
- Duration-based lengths resolve to `round(duration * sample_rate)` using ties-to-even rounding of the computed floating-point product. The resolved sample count must be positive.
- For a resolved length `N`, sample indices range from `0` to `N - 1`, and the represented duration is `N / sample_rate` seconds.
- Amplitudes are linear floating-point values. Finite values above nominal digital full scale are permitted where applicable; no implicit clipping or normalization is performed.
- Unsupported argument types raise `TypeError`; invalid parameter values generally raise `ValueError`. Boolean values are not accepted as numeric parameters. Common NumPy integer and real scalar types are supported where appropriate.

These functions target practical audio DSP parameter ranges. Floating-point precision, arithmetic representability, and platform allocation limits can constrain otherwise valid mathematical inputs.

## `time_axis()`

```python
time_axis(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
) -> NDArray[np.float64]
```

Generate sample timestamps in seconds, using `t[n] = n / sample_rate` for `n = 0, ..., N - 1`.

The represented interval is half-open: `[0, N / sample_rate)`. The final endpoint is excluded, and sample spacing is determined by the sample rate rather than the originally requested duration.

```python
t = time_axis(sample_rate=8, duration=0.5)
# array([0.   , 0.125, 0.25 , 0.375])
```

## `sine()`

```python
sine(
    frequency: float,
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> NDArray[np.float64]
```

Generate a sinusoidal signal using the discrete-time definition:

```text
x[n] = amplitude * sin(2 * pi * frequency * n / sample_rate + phase)
```

| Parameter | Description |
| --- | --- |
| `frequency` | Finite frequency in Hertz, strictly greater than zero and strictly below `sample_rate / 2`. |
| `amplitude` | Finite, nonnegative theoretical peak amplitude. Zero and values above `1.0` are valid. |
| `phase` | Finite initial phase in radians; not restricted to a particular interval. |

The maximum absolute sampled amplitude need not equal the specified amplitude because sample positions may not coincide with the sinusoidal peaks. The generator does not normalize the samples to force the peaks to match.

```python
import numpy as np

x = sine(
    1000.0,
    sample_rate=48000,
    duration=0.1,
    amplitude=0.5,
    phase=np.pi / 2,
)
# 4800 samples, starting at 0.5
```

For polarity inversion, use a phase shift of `pi` radians rather than a negative amplitude parameter. DC signals and intentional Nyquist or out-of-band sinusoidal generation are not supported by this function.

## `silence()`

```python
silence(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
) -> NDArray[np.float64]
```

Generate a signal consisting entirely of zeros. The sample rate is required even when an explicit sample count is supplied, for consistency with the other generators.

```python
x = silence(sample_rate=48000, num_samples=4)
# array([0., 0., 0., 0.])
```

## `impulse()`

```python
impulse(
    *,
    sample_rate: int,
    duration: float | None = None,
    num_samples: int | None = None,
    sample_index: int = 0,
    amplitude: float = 1.0,
) -> NDArray[np.float64]
```

Generate a signal with the specified amplitude at one sample index and zero at every other index.

| Parameter | Description |
| --- | --- |
| `sample_index` | Zero-based integer index in `[0, N)`, where `N` is the resolved sample count. Negative indices are not supported. |
| `amplitude` | Finite signed sample value. Negative, zero, and above-full-scale amplitudes are valid. |

```python
x = impulse(
    sample_rate=48000,
    num_samples=5,
    sample_index=2,
    amplitude=-0.5,
)
# array([0., 0., -0.5, 0., 0.])
```

With the default position and amplitude, the result represents a discrete-time unit impulse. Under zero-state conditions, the response of a linear time-invariant system to a unit impulse characterizes the system. Nonlinear systems generally cannot be characterized by a single impulse response.

## Example: controlled nonlinear processing

The generators can be combined directly with NumPy operations to prototype DSP algorithms without a custom signal container:

```python
import numpy as np
from dsp_lab.signals import sine, time_axis

sample_rate = 48000
num_samples = 4800

t = time_axis(sample_rate=sample_rate, num_samples=num_samples)
x = sine(1000.0, sample_rate=sample_rate, num_samples=num_samples)
y = np.tanh(2.0 * x)

assert t.shape == x.shape == y.shape
```

The original signal remains available for comparison with the processed signal. The nonlinear algorithm above is an illustrative NumPy operation, not a DSP Lab processing API.
