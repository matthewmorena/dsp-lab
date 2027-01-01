# Visualization Conventions

This document defines the visualization conventions for DSP Lab, introduced in
M004. It supplements [Signal Conventions](signal_conventions.md),
[Measurement Conventions](measurement_conventions.md), and
[Spectral Conventions](spectral_conventions.md).

Visualization is intended to make numerical DSP results easier to inspect,
interpret, and compare. Plots consume existing signals and analysis results;
they do not constitute an independent measurement or signal processing layer.

## 1. Scope

The initial `dsp_lab.visualization` module provides:

| Public interface | Purpose |
| --- | --- |
| `plot_waveform()` | Display samples against their discrete-time coordinates |
| `plot_amplitude_spectrum()` | Display normalized one-sided spectral amplitudes in linear or decibel units |
| `plot_transfer_function()` | Display evaluated input/output amplitude pairs for a static, memoryless transfer curve |

The visualization layer uses Matplotlib for rendering and the existing DSP Lab
modules for signal coordinates, spectral normalization, and amplitude level
conversion. It must not implement alternative mathematical definitions for
established measurements.

## 2. Dependencies and Figure Ownership

Matplotlib is an optional dependency exposed through the `visualization` extra.
The numerical core remains usable without plotting dependencies installed.

Visualization is enabled with:

```bash
python -m pip install -e ".[visualization]"
```

Development environments running the full test suite install both extras:

```bash
python -m pip install -e ".[dev,visualization]"
```

Only the data inputs to the initial plotting functions are positional. Sample
rates, display options, and the optional `ax` argument are keyword-only.

Axes ownership follows these rules:

- If `ax` is a Matplotlib `Axes`, add the requested data to that axes and return
  the same instance.
- If `ax` is `None` (the default), create a figure with one axes and return
  that axes.
- Unsupported values for `ax` raise `TypeError`.

A supplied axes is not cleared or replaced. Plotting functions append traces
and set the axis labels appropriate for the displayed quantities. A
multichannel plot also requests a legend as described in Section 3.

New axes use linear coordinate scales. Plotting on caller-provided axes does
not reset their scales, explicit limits, or aspect ratio. Callers may adjust
these properties after plotting and are responsible for ensuring that the
displayed coordinate scales remain appropriate for the data. Matplotlib's
ordinary autoscaling behavior applies when limits are not set explicitly.

Functions must not automatically show, save, or close figures, select a
Matplotlib backend, change global plotting configuration, or impose a
particular figure layout or style.

The caller is responsible for figure composition, styling, presentation,
export, and resource management, including closing figures when no longer
needed.

## 3. Channel Display and Plot Representation

Waveform and amplitude spectrum plotting follow the established channel
layout:

| Signal shape | Spectrum shape | Display |
| --- | --- | --- |
| `(N,)` | `(K,)` | One trace |
| `(1, N)` | `(1, K)` | One trace |
| `(C, N)` | `(C, K)` | One trace per channel |

Here, `N` is the observation length, `K = N // 2 + 1` is the number of
one-sided spectral bins, and `C` is the number of channels.

All channels share the same time or frequency coordinates and are plotted on
the same axes, in input channel order. No channel mixing, aggregation,
transposition, or stereo interpretation occurs.

When more than one channel is present, traces receive neutral labels of
`Channel 1`, `Channel 2`, and so on, and a legend is requested. Single-trace
plots do not automatically create legends. Callers may relabel traces or
modify legends, including when overlaying multiple observations.

The initial functions use line traces connecting supplied data points.
Connections between points are a visual aid only; they do not represent
additional samples, FFT bins, or reconstructed intermediate values.
Observations containing exactly one point use a visible point marker.

The plotting layer supplies the full set of points to Matplotlib. No implicit
downsampling, interpolation, smoothing, or data reduction is performed by
DSP Lab. Rendering remains subject to the display resolution, caller-selected
axis limits, and Matplotlib's rendering settings.

## 4. Waveform Visualization

Waveform plotting accepts a signal and an explicit sample rate, following the
shared audio input contract:

- Real, finite NumPy arrays with dtype `float32` or `float64`.
- Mono or channels-first arrays with nonempty dimensions.
- A positive integral sample rate in Hertz, excluding Boolean values.
- Finite samples outside nominal full scale are permitted.
- Read-only, non-contiguous, and supported non-native-byte-order arrays are
  valid.

Time coordinates are derived from the number of samples using
`dsp_lab.signals.time_axis()`, rather than from an independently supplied
duration or coordinate array.

For an observation of length `N` at sample rate `fs`, the plotted coordinates
are:

```text
t[n] = n / fs,  n = 0, 1, ..., N - 1
y[n] = x[n]
```

The plotted interval begins at zero and excludes the endpoint `N / fs`.
Sample values retain their sign and magnitude, including DC and finite
values outside nominal full scale. The displayed signal is not normalized,
clipped, rectified, or peak-matched.

| Axis | Label |
| --- | --- |
| Horizontal | Time (s) |
| Vertical | Amplitude (linear) |

To inspect a shorter portion of an observation, callers may set the axes
limits. This changes the visible interval, not the underlying samples or the
length of any separately computed spectrum.

## 5. Amplitude Spectrum Visualization

Amplitude spectrum plotting accepts a valid `Spectrum` result produced by
`dsp_lab.spectrum.compute_spectrum()`. It does not accept raw samples, a
standalone coefficient array, or a separately supplied sample rate.

The horizontal coordinates are obtained from `Spectrum.frequencies`.
Linear amplitudes are obtained from
`dsp_lab.spectrum.amplitude_spectrum()`. The existing spectral conventions
therefore determine frequency spacing, window normalization, DC and Nyquist
handling, amplitude scaling, and channel layout.

The plotting function does not repeat the FFT, change the observation length,
apply a new window, estimate off-bin magnitudes, or alter the spectral result.

All retained bins are included:

- DC at 0 Hz is retained.
- Even-length observations include the Nyquist bin.
- Odd-length observations end below Nyquist.
- A one-sample rectangular observation contains only a visible DC point.

Both supported analysis windows (rectangular and periodic Hann) may be
displayed. Plotting does not remove spectral leakage or compensate for
off-bin amplitude errors.

### Amplitude units

The `unit` argument accepts the case-sensitive strings `"linear"` (default)
and `"db"`.

Linear values are the existing normalized one-sided peak-amplitude
measurements. They are not RMS amplitudes, power measurements, power spectral
density, or loudness measurements.

Decibel values are derived using
`dsp_lab.metrics.amplitude_to_db()`, with the existing unity amplitude
reference. The display floor described below is applied only after
conversion.

| Axis | Label |
| --- | --- |
| Horizontal | Frequency (Hz) |
| Vertical (`unit="linear"`) | Peak amplitude (linear) |
| Vertical (`unit="db"`) | Peak amplitude (dBFS) |

The decibel label denotes amplitude level relative to nominal digital full
scale, not a power-based or loudness-calibrated measurement.

Frequency coordinates are linear in Hertz. Dedicated logarithmic-frequency
handling is deferred. A caller who selects a logarithmic axis is responsible
for handling the DC bin, which has no finite logarithmic coordinate.

### Decibel display floor

A zero linear amplitude maps to negative infinity under the measurement
conventions. A finite display floor is used for decibel plots so that zero
and very quiet bins can be rendered consistently.

The keyword-only parameter `db_floor` defaults to `-120.0` dBFS. It accepts a
finite real scalar representable in double precision, excluding Boolean
values. It is validated for either unit but affects rendering only when
`unit="db"`.

For each linear spectral amplitude `A[k]`, the displayed value is:

```text
level_db[k] = amplitude_to_db(A[k])
display_db[k] = max(level_db[k], db_floor)
```

With the default floor:

| Linear amplitude | Measured level | Displayed level |
| --- | --- | --- |
| 1.0 | 0 dBFS | 0 dBFS |
| 0.01 | -40 dBFS | -40 dBFS |
| 1e-6 | -120 dBFS (approximately) | -120 dBFS (approximately) |
| 1e-8 | -160 dBFS | -120 dBFS |
| 0.0 | Negative infinity | -120 dBFS |

The floor replaces plotted values below the threshold, including nonzero
components. It is not an axes limit, a measurement threshold, a modification
to the spectrum, or a statement about the physical noise floor. Different
levels below the display floor are intentionally indistinguishable in the plot.

No upper level limit or clipping to nominal full scale is applied. Linear
plots retain exact zero amplitudes and all representable normalized levels.

Calls to the measurement APIs retain their original behavior. The source
`Spectrum`, normalized amplitudes, and unfloored decibel measurements are not
modified by plotting. Quantitative comparisons should use the measurement
results rather than reading values from a floored plot.

## 6. Static Transfer Function Visualization

A static, memoryless transfer function relates an input amplitude to an output
amplitude without dependence on previous samples or internal processor state.

The visualization function accepts two caller-evaluated arrays,
`input_amplitudes` and `output_amplitudes`. These arrays describe paired
coordinates of the form:

```text
y[i] = f(x[i]),  i = 0, 1, ..., M - 1
```

The input coordinates represent evaluated amplitude values rather than a
time axis. Neither array requires a sample rate.

The initial input contract is:

- Both inputs are real, finite NumPy arrays with dtype `float32` or
  `float64`, following the shared floating-point audio conventions.
- Both arrays are one-dimensional, have identical lengths, and contain at
  least two points.
- Input coordinates are strictly increasing, without duplicate values.
- Output values may be positive, negative, zero, increasing, decreasing, or
  nonmonotonic.
- Finite values outside nominal full scale are permitted on either axis.
- Read-only, non-contiguous, and supported non-native-byte-order arrays are
  valid.

The plot preserves the supplied coordinate pairs and their order. It does
not sort points, remove duplicates, normalize amplitudes, infer a transfer
function from an arbitrary recording, or evaluate a processing algorithm.

| Axis | Label |
| --- | --- |
| Horizontal | Input amplitude (linear) |
| Vertical | Output amplitude (linear) |

The evaluated curve is displayed using linear amplitude coordinates on both
axes. An optional unity reference, equal data scaling on both axes, or
additional transfer curves may be added by the caller using Matplotlib.

Stateful transfer behavior, hysteresis, and time-dependent trajectories
require separate representations and are outside the initial transfer
function contract.

## 7. Validation, Precision, and Mutability

Plotting functions follow the established validation and precision policies
of the numerical modules wherever applicable.

| Condition | Behavior |
| --- | --- |
| Unsupported signal or transfer array type or dtype, including masked arrays | `TypeError` |
| Invalid array shape, empty signal, nonfinite samples, or invalid transfer coordinates | `ValueError` |
| Unsupported sample rate type, including Boolean values | `TypeError` |
| Nonpositive sample rate | `ValueError` |
| Input other than a `Spectrum` for spectral plotting | `TypeError` |
| Unsupported spectrum unit type | `TypeError` |
| Unrecognized spectrum unit string | `ValueError` |
| Unsupported display floor type | `TypeError` |
| Nonfinite display floor | `ValueError` |
| Display floor outside representable double-precision range | `FloatingPointError` |
| Unsupported axes type | `TypeError` |

A valid `Spectrum` is obtained from the spectral analysis API; arbitrary
direct construction remains unsupported. Visualization is not responsible for
revalidating manually assembled internal spectral metadata.

Coordinate and level calculations reuse existing numerical functions and
their precision and numerical range limitations. Required computations that
fail are not silently replaced by different values.

Transfer coordinate comparisons should use the supplied finite values in
double precision without introducing unnecessary subtraction or overflow.

Inputs should be validated and required plot data prepared before adding
artists or creating a new figure. Unexpected rendering or allocation
failures are governed by Matplotlib and the underlying numerical libraries.

Plotting must not mutate caller-provided signals, transfer coordinates, or
spectral analysis results. The expected side effect is the addition of plot
artists, labels, and applicable legends to the axes used.

## 8. Testing and Validation

Automated visualization tests use a noninteractive Matplotlib backend
(such as Agg), configured before importing pyplot. The library itself does
not select a backend. Figures created by tests are closed during cleanup.

Correctness is primarily verified through plotted artist data rather than
pixel-level comparisons.

Validation should cover:

- Expected waveform coordinates and signed sample values from analytical
  signals, including single-sample and silent observations.
- Spectrum coordinates and normalized amplitudes, including DC, Nyquist,
  odd-length observations, and both supported windows.
- Decibel conversion and configurable floor behavior, including zero, quiet
  nonzero bins, above-floor values, and positive dBFS levels.
- Channel trace counts, ordering, labels, and legends for mono and explicit
  channel dimensions.
- Transfer coordinate pairing, finite and ordered input validation, and
  nonmonotonic output values.
- Axes creation, caller-provided axes reuse, preservation of existing
  artists and explicit limits, and successful headless rendering.
- Supported dtypes, array views, nonmutation, invalid arguments, and
  validation before artist creation.

Coordinates and amplitudes should be checked against the established
numerical conventions using exact comparisons where guaranteed and
scale-appropriate tolerances otherwise. Rendering checks verify that figures
can be drawn, not that their pixels remain identical across platforms or
Matplotlib releases.

The full test suite runs with the visualization extra installed. A separate
core-only installation check verifies that the signal, measurement, and
spectrum modules remain importable and usable without Matplotlib.

### Controlled nonlinear comparison

The existing peak-matched tanh experiment from M002 and M003 is demonstrated
in the runnable [nonlinear comparison example](../examples/nonlinear_comparison.py).
It combines:

- Original and processed waveform traces, displaying a short time interval.
- Amplitude spectra computed over the complete observation.
- A separately evaluated static transfer curve using the same nonlinear
  expression and parameters.
- Existing peak, RMS, crest factor, and harmonic amplitude measurements.

The example uses a 1 kHz sine at 48 kHz over 0.1 seconds, with a theoretical
peak amplitude of 0.5 and a tanh drive of 2.0. The 4800-sample observation
gives 10 Hz FFT bin spacing. The example displays the first 3 ms of the
waveforms while retaining the complete observation for spectral analysis.
The spectrum display uses the default -120 dBFS floor.

The example illustrates numerical relationships between the processing
curve, waveform, and harmonic content. It does not establish that the
processing is alias-free or that the resulting signal is perceptually louder.

## 9. Scope and Evolution

The initial visualization module is deliberately limited to reusable,
offline plotting helpers. Additional plot types, logarithmic-frequency
conventions, advanced customization, and large-observation rendering
strategies may be introduced when supported by concrete research needs.

Matplotlib remains responsible for general-purpose plotting, figure
composition, export, and styling. Numerical analysis remains the
responsibility of the existing and future DSP Lab analysis modules.

Changes to the visualization conventions should be documented explicitly
and accompanied by appropriate tests.

See the [Visualization API](api/visualization.md) for function signatures,
parameter definitions, and plotting examples.
