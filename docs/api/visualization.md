# Visualization API

The `dsp_lab.visualization` module provides reusable Matplotlib-based utilities for displaying time-domain signals, normalized one-sided amplitude spectra, and static nonlinear transfer curves for offline audio DSP experimentation and validation.

Matplotlib is an optional dependency. From the repository root, install it with the visualization extra:

```bash
python -m pip install -e ".[visualization]"
```

```python
from dsp_lab.visualization import (
    plot_amplitude_spectrum,
    plot_transfer_function,
    plot_waveform,
)
```

See [Visualization Conventions](../visualization_conventions.md) for the rendering contract. The numerical definitions and input conventions are established in [Signal Conventions](../signal_conventions.md), [Measurement Conventions](../measurement_conventions.md), and [Spectral Conventions](../spectral_conventions.md).

## Shared conventions

All three functions accept an optional keyword-only `ax` argument and return a Matplotlib `Axes` instance.

- If `ax=None` (default), a new figure with one axes is created.
- If a Matplotlib `Axes` is supplied, the function adds the plot to that axes and returns the same instance. Existing plot data is not cleared. Axis labels are set to describe the plotted quantities.
- New axes use linear coordinate scales. Caller-selected scales, explicit axis limits, and aspect ratios on supplied axes are preserved; normal Matplotlib autoscaling applies when limits are unspecified.
- Plotting functions do not show, save, or close figures, select a backend, or change global plotting configuration. Callers control figure composition, styling, and export.
- Inputs and analysis results are not mutated. Plotting does not introduce clipping, normalization, interpolation, or downsampling.

Waveform and amplitude spectrum plots share the established channels-first representation. For an observation of length `N`, `K = N // 2 + 1` retained spectrum bins, and `C` channels:

| Signal shape | Spectrum shape | Traces |
| --- | --- | --- |
| `(N,)` | `(K,)` | One |
| `(1, N)` | `(1, K)` | One |
| `(C, N)` | `(C, K)` | `C`, in input channel order |

Channels are displayed independently on shared coordinates. When multiple channels are present, traces are labeled `Channel 1`, `Channel 2`, and so on, and a legend is requested. Single-trace plots do not automatically create a legend. Single-point waveform and spectrum observations use a visible point marker.

Line segments connect existing data points for visualization only. They do not represent additional samples, FFT bins, or increased spectral resolution.

## `plot_waveform()`

```python
plot_waveform(
    signal: NDArray,
    *,
    sample_rate: int,
    ax: Axes | None = None,
) -> Axes
```

Plot signed sample amplitudes against their time coordinates.

| Parameter | Description |
| --- | --- |
| `signal` | A finite, real NumPy array with dtype `float32` or `float64`, following the shared [signal input contract](../signal_conventions.md). The last axis is time. |
| `sample_rate` | Required positive integral sample rate in Hertz. Boolean values are not valid. |
| `ax` | Optional caller-provided Matplotlib axes. |

The time axis is obtained from `dsp_lab.signals.time_axis()` using the signal's actual sample count. The first sample has coordinate zero and the last has coordinate `(N - 1) / sample_rate`. The endpoint `N / sample_rate` is excluded.

The horizontal axis is labeled **Time (s)** and the vertical axis **Amplitude (linear)**. Signed samples, DC offsets, silence, and finite amplitudes outside nominal full scale are preserved.

```python
from matplotlib import pyplot as plt
from dsp_lab.signals import sine
from dsp_lab.visualization import plot_waveform

signal = sine(
    frequency=1000.0,
    sample_rate=48000,
    duration=0.1,
    amplitude=0.5,
)

ax = plot_waveform(signal, sample_rate=48000)
ax.set_xlim(0.0, 0.003)
plt.show()
```

The visible waveform contains the first three cycles. The trace itself still contains all 4800 samples; changing the axes limits does not change the original signal or the observation used in a separate spectral analysis.

## `plot_amplitude_spectrum()`

```python
plot_amplitude_spectrum(
    spectrum: Spectrum,
    *,
    unit: Literal["linear", "db"] = "linear",
    db_floor: Real = -120.0,
    ax: Axes | None = None,
) -> Axes
```

Plot normalized one-sided spectral amplitudes from an existing `Spectrum` result.

| Parameter | Description |
| --- | --- |
| `spectrum` | A valid `Spectrum` returned by [`compute_spectrum()`](spectrum.md#compute_spectrum), with its original analysis metadata. |
| `unit` | Case-sensitive display unit: `"linear"` (default) or `"db"`. |
| `db_floor` | Finite real scalar specifying the minimum displayed decibel level relative to unity. Defaults to `-120.0` dBFS. It is validated regardless of the selected unit but affects only decibel plots. |
| `ax` | Optional caller-provided Matplotlib axes. |

Frequency coordinates come from `Spectrum.frequencies`; normalized amplitudes come from `dsp_lab.spectrum.amplitude_spectrum()`. Both rectangular and periodic Hann spectra are supported, preserving their existing normalization and window behavior without recomputing the FFT.

DC at 0 Hz is retained. Nyquist is included for even observation lengths; odd observations end below Nyquist. A one-sample rectangular observation displays a single DC point.

The horizontal axis is labeled **Frequency (Hz)**. Linear plots use **Peak amplitude (linear)** and decibel plots use **Peak amplitude (dBFS)**. These are one-sided peak-amplitude measurements, not RMS, power, power spectral density, or loudness.

### Decibel display floor

For decibel plots, the display transformation is:

```text
level_db = amplitude_to_db(linear_amplitude)
display_db = max(level_db, db_floor)
```

Zero magnitudes convert to negative infinity under the measurement conventions, then are rendered at the finite display floor. Nonzero magnitudes below the floor are rendered at the same level. Linear plots retain their original amplitude values, including exact zeros.

The floor is a rendering threshold, not a measurement threshold or noise floor, and does not set the axes limits. It neither limits positive dBFS levels nor modifies the original spectrum. Use the measurement APIs directly when a quantitative comparison requires values below the display floor.

```python
from matplotlib import pyplot as plt
from dsp_lab.signals import sine
from dsp_lab.spectrum import compute_spectrum
from dsp_lab.visualization import plot_amplitude_spectrum

signal = sine(
    frequency=1000.0,
    sample_rate=48000,
    num_samples=4800,
    amplitude=0.5,
)

spectrum = compute_spectrum(signal, sample_rate=48000, window="hann")

ax = plot_amplitude_spectrum(
    spectrum,
    unit="db",
    db_floor=-100.0,
)
ax.set_xlim(0.0, 5000.0)
plt.show()
```

For this isolated, coherent tone, the normalized fundamental amplitude is approximately 0.5, or -6.02 dBFS. The Hann-windowed spectrum also contains nonzero neighboring bins due to the analysis window. The optional x-axis limit changes only the visible frequency range, and coherent-gain correction does not remove leakage or guarantee off-bin amplitude accuracy.

Frequency plotting uses linear Hertz coordinates. If a caller selects a logarithmic frequency axis, the DC bin requires explicit consideration because 0 Hz has no finite logarithmic coordinate.

## `plot_transfer_function()`

```python
plot_transfer_function(
    input_amplitudes: NDArray,
    output_amplitudes: NDArray,
    *,
    ax: Axes | None = None,
) -> Axes
```

Plot evaluated input/output amplitude pairs describing a static, memoryless transfer curve.

| Parameter | Description |
| --- | --- |
| `input_amplitudes` | One-dimensional, finite real NumPy array of dtype `float32` or `float64`, containing strictly increasing input coordinates. |
| `output_amplitudes` | One-dimensional, finite real NumPy array of dtype `float32` or `float64`, containing the corresponding output values. |
| `ax` | Optional caller-provided Matplotlib axes. |

Both arrays must contain at least two points and have matching shapes. Input coordinates need not be uniformly spaced, but duplicate and descending input values are rejected. Output values may be nonmonotonic. Finite out-of-range amplitudes are permitted on both axes.

The horizontal axis is labeled **Input amplitude (linear)** and the vertical axis **Output amplitude (linear)**. No sample rate is required. The caller supplies the evaluated pairs; the library does not evaluate a processor, sort the data, normalize amplitudes, or infer a curve from an arbitrary recording.

```python
import numpy as np
from matplotlib import pyplot as plt
from dsp_lab.visualization import plot_transfer_function

inputs = np.linspace(-0.5, 0.5, 1001)
peak = 0.5
drive = 2.0
outputs = peak * np.tanh(drive * inputs / peak) / np.tanh(drive)

fig, ax = plt.subplots()
ax.plot(inputs, inputs, linestyle="--", label="Unity")
plot_transfer_function(inputs, outputs, ax=ax)
ax.lines[-1].set_label("Tanh")
ax.set_aspect("equal", adjustable="box")
ax.legend()
plt.show()
```

The unity line, equal data scaling, and legend are caller-managed. The tanh expression is an illustrative NumPy operation, not a built-in DSP Lab processing algorithm. This static representation does not describe stateful behavior, hysteresis, or time-dependent trajectories.

## Validation and numerical behavior

The plotting APIs reuse the existing signal validation contract wherever applicable. Finite `float32` and `float64` input arrays, including read-only, non-contiguous, and supported non-native-byte-order views, are valid. Coordinate and level calculations follow existing numerical conventions.

| Condition | Behavior |
| --- | --- |
| Unsupported signal or transfer array type or dtype, including masked arrays | `TypeError` |
| Invalid array shape, empty signal, nonfinite samples, or invalid transfer coordinates | `ValueError` |
| Unsupported sample rate type (including Boolean values) | `TypeError` |
| Nonpositive sample rate | `ValueError` |
| Input other than a `Spectrum` for spectrum plotting | `TypeError` |
| Non-string `unit` | `TypeError` |
| Unrecognized `unit` string | `ValueError` |
| Unsupported `db_floor` type (including Boolean values) | `TypeError` |
| Nonfinite `db_floor` | `ValueError` |
| Display floor conversion overflowing double precision | `FloatingPointError` |
| Unsupported `ax` type | `TypeError` |

Errors from the underlying numerical APIs, including overflowing spectral amplitudes, propagate to the caller. Valid finite values are not a guarantee of successful rendering at extreme numerical ranges. Matplotlib rendering settings and platform resource limits can constrain the display of otherwise valid data.

A valid spectrum is obtained through `compute_spectrum()`; arbitrary direct construction remains unsupported. Plot data is validated and prepared before creating a figure or adding artists, so normal input-validation failures leave supplied axes unchanged.

## Example: combined nonlinear processing comparison

The runnable [nonlinear comparison example](../../examples/nonlinear_comparison.py) combines all three public plotting functions with the time-domain and harmonic analysis APIs.

After installing the visualization extra, run from the repository root:

```bash
python examples/nonlinear_comparison.py
```

The example generates a 1 kHz, 0.5-peak sinusoid at 48 kHz over 0.1 s and applies a peak-matched tanh transformation with a drive of 2.0. It displays a short interval of the original and processed waveforms, a separately evaluated static transfer curve, and amplitude spectra computed over the full observation.

Expected numerical results (rounded):

| Measurement | Original | Processed |
| --- | ---: | ---: |
| Sample peak | 0.5000 | 0.5000 |
| RMS amplitude | 0.3536 | 0.4161 |
| Crest factor (dB) | 3.0103 | 1.5950 |
| Fundamental amplitude (H1) | 0.5000 | 0.5798 |
| Third-harmonic amplitude (H3) | Approximately 0 | 0.0979 |
| Fifth-harmonic amplitude (H5) | Approximately 0 | 0.0223 |

The spectrum uses the default -120 dBFS display floor. A waveform zoom does not alter the 4800-sample observation used for the spectra, which have 10 Hz bin spacing.

These results illustrate the changes to waveform shape, harmonic content, RMS amplitude, and crest factor at a matched sample peak. Rounded zeros may contain small numerical residue. The example does not establish that processing is alias-free, quantify perceptual loudness, or provide a library saturation processor.
