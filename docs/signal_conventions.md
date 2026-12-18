# Signal Conventions

This document defines the foundational signal representation and numerical conventions for DSP Lab. These conventions apply to public audio signal APIs unless a function explicitly documents an exception.

DSP Lab is an offline audio DSP experimentation, analysis, and validation library. Its conventions prioritize numerical accuracy, reproducibility, composability, and interoperability with NumPy and other scientific computing libraries.

The library targets practical audio DSP parameter ranges. Finite parameter values do not guarantee numerical accuracy or representability at extreme magnitudes.

Floating-point precision, intermediate arithmetic, and platform allocation limits may constrain otherwise valid mathematical inputs.

## 1. Signal Representation

Audio signals are represented by NumPy `ndarray` objects containing real-valued floating-point samples. Core DSP functions do not require a custom signal container or embedded metadata.

Supported shapes are:

| Signal | Shape |
| --- | --- |
| Mono | `(num_samples,)` |
| Explicit single-channel buffer | `(1, num_samples)` |
| Multichannel | `(num_channels, num_samples)` |

The last axis (`-1`) is always the time axis. Two-dimensional signals use a channels-first layout. Functions must not infer or automatically transpose samples-first inputs. Callers are responsible for converting external data to the appropriate layout.

Generators return one-dimensional mono signals by default. General-purpose audio analysis functions should support both one-dimensional and two-dimensional inputs where applicable. Channel aggregation, output shape, and any exceptions to multichannel support must be documented by the function.

## 2. Numerical Precision

- Signal generators produce `numpy.float64` arrays by default.
- Core audio analysis functions accept `numpy.float32` and `numpy.float64` signal arrays.
- Numerically sensitive calculations should use double precision, including intermediate arithmetic where needed.
- Functions must document any different precision requirements or output dtype guarantees.

Single-precision experiments can be performed explicitly by converting reference signals to `float32`. A generator-specific `dtype` parameter is deferred until a practical need arises.

## 3. Amplitude and Levels

Samples represent linear floating-point amplitude. Nominal digital full scale corresponds to an absolute amplitude of `1.0`.

Finite samples outside `[-1.0, 1.0]` are valid. Functions must not implicitly clip, normalize, or constrain signals to nominal full scale.

For sinusoidal generators, amplitude denotes peak amplitude, not RMS amplitude. The amplitude parameter scales the underlying sinusoid; the maximum sampled magnitude need not equal that parameter if the discrete sample positions do not coincide with a peak.

Amplitude levels relative to a reference amplitude of `1.0` are defined as:

```text
level_db = 20 * log10(abs(amplitude))
amplitude_magnitude = 10 ** (level_db / 20)
```

Zero magnitude corresponds to negative infinity in decibels. Measurement functions must not introduce an arbitrary finite floor; visualization functions may apply a documented display floor.

RMS levels use the same amplitude reference of `1.0`, without a sine-wave calibration offset. For a unit-amplitude sine sampled over complete cycles under suitable sampling conditions, the analytical RMS is `1 / sqrt(2)` and the RMS level is approximately `-3.0103 dBFS`.

Sinusoidal amplitude parameters represent nonnegative peak magnitudes. Polarity inversion can be expressed through a phase shift of pi radians.

Impulse amplitude parameters represent signed sample values and may be positive, negative, or zero.

## 4. Sample Rate and Units

Sample rates are supplied explicitly as positive integers in Hertz for operations that depend on physical time or frequency. There is no implicit default sample rate.

Sample-value-only operations (such as sample peak, RMS, and static waveshaping) do not require a sample rate.

Public APIs use the following units unless explicitly documented otherwise:

| Quantity | Unit |
| --- | --- |
| Sample rate | Hertz |
| Frequency | Hertz |
| Phase | Radians |
| Duration | Seconds |
| Signal length | Integer samples |
| Sample amplitude | Linear amplitude |
| Relative amplitude level | Decibels |

When an operation changes the sample rate, callers must track the new rate explicitly unless the operation returns it as metadata.

## 5. Signal Length and Duration

Length-based generators accept exactly one of `duration` (seconds) or `num_samples` (integer samples).

For duration-based generation, the sample count is resolved using:

```python
num_samples = round(duration * sample_rate)
```

The rounding rule is nearest integer with ties to even, as implemented by Python's `round()` on the computed floating-point product.

The actual represented duration is:

```text
actual_duration = num_samples / sample_rate
```

It may differ slightly from the requested duration. The initial generators require a strictly positive resolved sample count. Supplying both length arguments, neither argument, or a length that resolves to zero or fewer samples is invalid.

## 6. Discrete-Time Indexing

Generated signals begin at sample index zero. For a signal of length `N` sampled at `fs`, the valid indices are `0` through `N - 1`, and the time coordinate of sample `n` is `n / fs`.

The interval is half-open: `[0, N / fs)`. The endpoint `N / fs` is not an additional sample.

Time coordinates should be derived from sample indices rather than from a floating-point step or an inclusive endpoint:

```python
n = np.arange(num_samples, dtype=np.float64)
t = n / sample_rate
```

The reference sinusoidal definition is:

```text
x[n] = A * sin(2 * pi * f * n / fs + phase)
```

The initial standard sine generator requires frequency strictly greater than zero and strictly below the Nyquist frequency (`sample_rate / 2`). Intentional out-of-band and Nyquist-frequency experiments may be supported through an explicit API in the future.

## 7. Determinism and Randomness

Deterministic generators must not depend on global random state. Identical parameters should produce identical results within a fixed execution environment.

Future stochastic generators should support caller-controlled NumPy `Generator` instances. Experiments requiring reproducibility should explicitly seed their generators and record relevant configuration.

A seed alone does not guarantee identical random streams across all future dependency versions and environments. Long-lived numerical reference fixtures should retain the generated samples or record sufficient environment and generator information for reproduction.

## 8. Mutability and Side Effects

Public library functions must not mutate input signal arrays unless an explicitly documented API permits it. This allows the same source signal to be used in controlled comparisons between algorithms.

This convention does not require arrays to be immutable, guarantee that every returned array owns its memory, or prohibit users from performing their own in-place NumPy operations.

## 9. Validation and Failure Behavior

Public audio APIs should fail explicitly for invalid inputs rather than silently correcting them.

Ordinary signal APIs require real, finite floating-point audio arrays of the supported dimensionality. Integer PCM conversion, complex-valued analysis, and other specialized representations require explicit operations or separately documented APIs.

The initial signal generators reject:

- Nonpositive or non-integer sample rates.
- Non-integer explicit sample counts.
- Missing or conflicting length arguments.
- Nonfinite or nonpositive durations, or durations resolving to a nonpositive sample count.
- Nonfinite amplitude and phase parameters.
- Frequencies outside the supported range for the standard sine generator.

A valid finite amplitude above nominal full scale is not an error. Invalid parameter values should generally raise `ValueError`; unsupported argument types may raise `TypeError`. Individual functions should document their precise validation behavior.

The handling of empty analysis buffers, zero-energy ratios, and other measurement-specific edge cases will be established with the relevant measurement APIs. Finite-input validation for ordinary audio operations does not prohibit specialized diagnostics that intentionally inspect nonfinite values.

## 10. Numerical Validation

Tests should use analytically predictable signals wherever possible. Floating-point calculations should generally be compared using explicit numerical tolerances rather than exact equality. Exact comparisons remain appropriate for discrete properties such as shape, sample count, dtype, and exact values where guaranteed by the operation.

Tolerances should reflect the algorithm, input scale, and numerical precision rather than relying on a single global threshold. Cross-language comparisons must account for differences in floating-point precision and numerical implementations.

The library targets practical audio DSP parameter ranges. Finite parameter values do not guarantee numerical accuracy or representability at extreme magnitudes.

Floating-point precision, intermediate arithmetic, and platform allocation limits may constrain otherwise valid mathematical inputs.

## 11. Scope and Evolution

These conventions establish the initial contract for signal generation and subsequent audio analysis modules. Optional signal metadata containers, additional precision controls, stochastic generator signatures, and intentional out-of-band signal generation may be introduced later when supported by concrete research requirements.

Changes to established conventions should be documented explicitly and accompanied by appropriate tests.
