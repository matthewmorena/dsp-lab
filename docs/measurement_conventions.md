# Measurement Conventions

This document defines the foundational time-domain measurement conventions for DSP Lab. It supplements [Signal Conventions](signal_conventions.md), which defines the representation and numerical contract for audio signals.

The measurement APIs prioritize mathematical clarity, reproducibility, numerical accuracy, and interoperability with NumPy. They are intended for offline audio DSP experimentation and validation, rather than emulating the calibration or behavior of a particular audio meter.

## 1. Scope

The initial measurement module, `dsp_lab.metrics`, provides the following public functions:

| Function | Measurement |
| --- | --- |
| `peak_amplitude()` | Maximum absolute sample amplitude |
| `dc_offset()` | Arithmetic mean of sample amplitudes |
| `signal_energy()` | Sum of squared sample amplitudes |
| `mean_square()` | Mean squared sample amplitude |
| `rms_amplitude()` | Root mean square amplitude |
| `amplitude_to_db()` | Amplitude magnitude to decibels |
| `db_to_amplitude()` | Decibels to amplitude magnitude |
| `crest_factor()` | Ratio of sample peak amplitude to RMS amplitude |

None of these functions requires a sample rate. They quantify discrete sample values or convert numerical levels, without interpreting physical time or frequency.

True peak estimation, perceptual loudness, spectral measurements, time-varying measurements, channel aggregation utilities, and normalization are outside the initial scope.

## 2. Audio Input Contract

Signal measurement functions accept real-valued NumPy arrays with dtype `float32` or `float64` and the following shapes:

| Input | Shape |
| --- | --- |
| Mono | `(N,)` |
| Explicit single-channel buffer | `(1, N)` |
| Multichannel | `(C, N)` |

The time axis is always the last axis. Two-dimensional inputs use channels-first layout. The sample count and, where applicable, the channel count must be strictly positive.

All sample values must be finite. Finite values outside nominal digital full scale remain valid and are not implicitly clipped or normalized.

Read-only arrays, non-contiguous arrays, and array views are valid inputs. Functions must not mutate observable input data, including when a double-precision representation shares memory with the provided array.

Unsupported input types and dtypes raise `TypeError`. Invalid dimensionality, empty sample or channel dimensions, and nonfinite sample values raise `ValueError`.

Integer PCM arrays, complex arrays, Python lists, scalar values, masked arrays (even if no samples are masked), and arrays with more than two dimensions are not supported by ordinary audio measurement functions. The separate element-wise decibel conversions have their own input contract.

## 3. Channel Behavior and Return Types

All signal measurements operate independently along the time axis. No implicit aggregation, summation, averaging, mixing, or channel-axis inference is performed.

| Input shape | Result |
| --- | --- |
| `(N,)` | Python `float` |
| `(1, N)` | `float64` array of shape `(1,)` |
| `(C, N)` | `float64` array of shape `(C,)` |

Explicit channel dimensions are preserved in the result, even for one-channel two-dimensional inputs. Results follow the input channel order.

Cross-channel measurements may be constructed by callers using explicit aggregation, for example:

```python
global_peak = np.max(peak_amplitude(stereo))
total_energy = np.sum(signal_energy(stereo))
combined_rms = np.sqrt(np.mean(mean_square(stereo)))
```

The combined RMS example assumes that the channels share the same sample count. An average of channel RMS values is not generally equivalent to combined RMS.

## 4. Mathematical Definitions

In the following definitions, `x[n]` denotes the samples of one channel, `N` is the sample count, and the summation or maximum is taken over indices from `0` to `N - 1`.

### Sample peak amplitude

```text
peak = max(abs(x[n]))
```

Peak amplitude is a nonnegative magnitude relative to the library's linear amplitude convention. It measures only the samples in the array and is not an estimate of intersample or reconstructed true peak.

### DC offset

```text
dc = sum(x[n]) / N
```

DC offset is the signed arithmetic mean of the observed samples. No absolute value, DC removal, or mean subtraction is performed before other measurements. A finite observation interval need not have zero mean even when the underlying periodic waveform has no DC component.

### Discrete-time signal energy

```text
energy = sum(abs(x[n]) ** 2)
```

Energy denotes the discrete sum of squared amplitudes, not a physical energy measurement in joules or a time integral. It depends on observation length and is not normalized by sample count or sample rate.

### Mean square

```text
mean_square = sum(abs(x[n]) ** 2) / N
```

Mean square quantifies average squared amplitude over the observation interval. It is sometimes described as average signal power in this discrete, normalized representation.

### RMS amplitude

```text
rms = sqrt(sum(abs(x[n]) ** 2) / N)
```

RMS is a nonnegative amplitude magnitude in the same linear amplitude scale as the original signal. It includes DC content and does not subtract the signal mean. AC-only RMS, if needed, is calculated from a signal whose DC component has explicitly been removed by the caller.

The mathematical relationships among energy, mean square, and RMS do not require one public function to call another. Intermediate values may not be representable even when the final result is representable.

## 5. Decibel Conversions

Amplitude conversions follow the unity reference convention established in [Signal Conventions](signal_conventions.md):

```text
level_db = 20 * log10(abs(amplitude))
amplitude_magnitude = 10 ** (level_db / 20)
```

A magnitude of 1.0 corresponds to 0 dB relative to unity. No sine-wave calibration offset, implicit reference adjustment, clipping, or arbitrary decibel floor is applied.

For normalized audio amplitude, the result expresses a level relative to nominal digital full scale (dBFS). For an amplitude ratio supplied by the caller, the result expresses a relative gain or level difference in dB.

Negative linear amplitudes are valid and are converted using their absolute magnitude. The inverse conversion returns a nonnegative magnitude and does not recover the original sign.

`amplitude_to_db()` maps zero (including signed zero) to negative infinity. `db_to_amplitude()` maps negative infinity to zero. NaN and positive infinity are invalid conversion inputs; negative infinity is only permitted as input to `db_to_amplitude()`.

### Conversion inputs and outputs

Unlike signal measurements, conversions are element-wise operations and do not enforce audio-array dimensionality or channel layout.

- Accept supported real numeric Python or NumPy scalars, excluding booleans.
- Accept real numeric NumPy arrays with integer or floating-point dtypes, excluding boolean, complex, object, and other nonnumeric dtypes. Masked arrays are not accepted, even if no elements are masked.
- Integer values are interpreted as numerical amplitudes or levels, not PCM samples; no implicit PCM normalization is performed.
- Scalars return Python floats. NumPy arrays return `float64` arrays preserving their shape, including zero-dimensional and empty arrays.
- Inputs are not mutated.

Unsupported types or dtypes raise `TypeError`. NaN or disallowed infinity raises `ValueError`. Numeric conversion to double precision and the final calculation remain subject to floating-point range limitations.

Power-based decibel conversions may be introduced when spectral analysis requires them. Custom reference arguments are deferred; callers may calculate an explicit ratio before converting.

## 6. Crest Factor

Crest factor quantifies the ratio of sample peak amplitude to RMS amplitude:

```text
crest_linear = peak / rms
crest_db = 20 * log10(crest_linear)
```

For nonzero signals, crest factor is dimensionless and is at least one in exact arithmetic. Its decibel representation is at least zero in exact arithmetic.

The public `crest_factor()` function supports a keyword-only `unit` parameter with values `"linear"` (default) and `"db"`. Unit names are case-sensitive. Non-string unit arguments raise `TypeError`, and unsupported string values raise `ValueError`.

The crest factor of an all-zero signal is mathematically undefined (0/0). Return NaN for silent channels in either representation, without emitting a divide-by-zero warning. A silent channel does not invalidate measurements for other channels.

A NaN result in this case represents an undefined measurement of valid input, not acceptance of a nonfinite sample array.

Crest factor is invariant under nonzero uniform gain in exact arithmetic. It is a useful description of the relationship between instantaneous peaks and average amplitude, but is not a comprehensive measure of perceived loudness, musical dynamics, transient quality, or sound quality.

## 7. Numerical Precision and Stability

Signal measurements and conversions use double-precision arithmetic. Audio sample arrays must be promoted to `float64` before sensitive intermediate calculations, not merely before accumulation or return.

Avoid unnecessary intermediate overflow and underflow when the mathematical final result is representable. For RMS, a suitable approach for a nonzero channel is:

```text
m = max(abs(x[n]))
normalized = x / m
rms = m * sqrt(mean(normalized ** 2))
```

An all-zero channel has RMS zero and must be handled without division by zero. The scaling factor is calculated independently for each channel. This scaling is an internal numerical technique and must not modify or normalize the caller's input signal.

For crest factor, computing the RMS of peak-scaled samples and using the equivalent ratio can avoid dividing by an RMS that has underflowed or lost precision at extremely small amplitudes.

Where practical, energy, mean square, and DC offset should also avoid avoidable intermediate range errors. Mathematical identities between measurements should hold within appropriate floating-point tolerance for representable results.

An overflowing final result from a valid input raises `FloatingPointError` rather than silently returning positive or negative infinity. For multichannel or element-wise array operations, an overflowing result in any element fails the call. Underflow of a final result that is too small to represent is permitted, including rounding to zero.

Intentional nonfinite results, such as the decibel level of zero and crest factor of silence, are exceptions and must not be treated as arithmetic errors.

The library targets practical audio DSP parameter ranges. These techniques do not guarantee exact arithmetic, arbitrary-precision results, perfect cancellation, or uniform relative accuracy for all extreme floating-point inputs.

## 8. Testing and Validation

Tests should use analytically predictable reference signals, including M001 generators, constants, and manually constructed arrays.

| Measurement | Coherently sampled unit sine* | Unit impulse | Silence | Constant 0.5 |
| --- | --- | --- | --- | --- |
| Sample peak | 1 | 1 | 0 | 0.5 |
| DC offset | 0 | 1/N | 0 | 0.5 |
| Energy | N/2 | 1 | 0 | N/4 |
| Mean square | 1/2 | 1/N | 0 | 1/4 |
| RMS | 1/sqrt(2) | 1/sqrt(N) | 0 | 0.5 |
| Linear crest factor | sqrt(2) | sqrt(N) | NaN | 1 |

*Assumes a complete number of cycles with suitable sampling below Nyquist and sample positions reaching the nominal sine peak.

In addition to reference values, validate:

- Correct scalar and per-channel return shapes and double-precision results.
- Independence of channels, including silent and nonsilent channels in the same buffer.
- Acceptance of read-only and non-contiguous inputs without mutation.
- Consistent validation of unsupported types, dtypes, shapes, and nonfinite samples.
- Gain scaling of peak, RMS, mean square, and energy.
- Crest factor invariance under nonzero gain.
- Relationships between energy, mean square, and RMS where the relevant results are representable.
- Amplitude-to-decibel round trips (which preserve magnitude, not sign).
- Explicit handling of silence, undefined ratios, and numerical range limitations.
- Numerically stable behavior for selected extreme inputs, without promising arbitrary-precision arithmetic.

Choose absolute and relative tolerances according to the algorithm, input amplitude, expected result, and input precision. Exact equality is appropriate only for properties and results guaranteed to be exact.

## 9. Scope and Evolution

These conventions establish the baseline for M002. Higher-level channel aggregation, specialized signal representations, additional reference levels, power-based decibel conversions, and standardized loudness measurements may be introduced in subsequent milestones.

Changes to these conventions should be documented explicitly and accompanied by appropriate tests.
