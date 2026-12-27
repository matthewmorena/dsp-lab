# Spectral Conventions

This document defines the spectral and harmonic analysis conventions for DSP Lab, introduced in M003. It supplements [Signal Conventions](signal_conventions.md) and [Measurement Conventions](measurement_conventions.md).

The initial API prioritizes mathematically interpretable, reproducible measurements of controlled audio signals. It is intended for offline DSP research and validation, rather than emulating a particular spectrum analyzer.

## 1. Scope

The `dsp_lab.spectrum` module provides:

| Public interface | Purpose |
| --- | --- |
| `frequency_axis()` | Generate one-sided FFT frequency coordinates in Hertz |
| `Spectrum` | Retain complex FFT coefficients and analysis metadata |
| `compute_spectrum()` | Apply an optional window and compute a one-sided complex FFT |
| `amplitude_spectrum()` | Derive normalized, one-sided linear amplitude measurements |
| `harmonic_amplitudes()` | Measure bin-aligned harmonics of a known fundamental |

The raw complex spectrum is the foundation. Amplitude and harmonic measurements are derived from it without repeating the FFT.

Decibel conversion of amplitude measurements uses the existing `dsp_lab.metrics.amplitude_to_db()` function. A dedicated phase API is deferred, although the complex coefficients retain phase information.

Power spectra and power spectral density, inverse transforms, zero-padding, off-bin frequency estimation, automatic fundamental detection, time-frequency analysis, specialized distortion metrics, and visualization are outside the initial scope.

## 2. Input Contract

Signal inputs follow the established measurement contract:

- Real NumPy arrays with dtype `float32` or `float64`; promote to double precision before windowing or spectral calculations.
- Mono signals have shape `(N,)`; explicit single-channel buffers have shape `(1, N)`; multichannel signals have shape `(C, N)`.
- The last axis is time. All dimensions must be positive.
- All samples must be finite. Finite samples outside nominal full scale are permitted.
- Read-only arrays, non-contiguous arrays, array views, and supported non-native-byte-order dtypes are valid. Inputs must not be mutated.
- Masked arrays, lists, scalar signals, and unsupported dtypes are rejected.

The sample rate is a required positive integer in Hertz, following the shared signal convention. Boolean values are not valid numeric arguments. The sample rate must be representable as a finite double-precision value for frequency calculations.

The frequency-axis utility accepts a positive integral sample count, `num_samples`, rather than a signal or duration. An FFT performed on a signal uses its actual sample count. The FFT length equals the observation length; there is no implicit zero-padding or truncation.

Window names are case-sensitive strings: `"rectangular"` (default) and `"hann"` (periodic Hann). A rectangular observation permits one or more samples. The periodic Hann window requires at least two samples.

No implicit DC removal, amplitude normalization, channel aggregation, bin-axis inference, or waveform preprocessing occurs.

Unsupported types or dtypes raise `TypeError`. Invalid parameter values, signal shapes, empty arrays, unsupported window strings, and nonfinite signal samples raise `ValueError`. Numerical range failures are handled as described in Section 8.

## 3. Frequency Coordinates and Channel Layout

Let `N` be the original sample count, `C` the number of channels, and `fs` the sample rate in Hertz.

For a real-valued signal, retain the nonnegative-frequency half of the DFT:

```text
K = floor(N / 2) + 1
df = fs / N
f[k] = k * df,  k = 0, 1, ..., K - 1
```

Here, `K` is the number of retained bins and `df` is the bin spacing in Hertz.

The first bin is DC (0 Hz). When `N` is even, the last bin is exactly Nyquist in mathematical arithmetic (`fs / 2`). When `N` is odd, the highest bin lies strictly below Nyquist. A one-sample observation contains only a DC bin.

Bin spacing is not a general guarantee of the ability to distinguish nearby frequencies. Observation length, window main-lobe width, relative amplitudes, and other signal characteristics affect frequency discrimination.

The frequency axis is a shared one-dimensional `float64` array of shape `(K,)`. No additional channel dimension is necessary because every channel shares the same sample rate and observation length.

| Input signal shape | Complex coefficient and amplitude spectrum shape |
| --- | --- |
| `(N,)` | `(K,)` |
| `(1, N)` | `(1, K)` |
| `(C, N)` | `(C, K)` |

Spectral results preserve channel order and the number of input dimensions. The last axis represents frequency instead of time.

The original sample count must be retained: both an eight-sample and a nine-sample observation produce five one-sided bins, but their frequency coordinates and scaling of the last bin differ.

## 4. Complex Spectrum Representation

The implementation uses NumPy's real FFT as the numerical primitive (`np.fft.rfft(..., axis=-1, norm="backward")`). For windowed real samples, the forward DFT convention is:

```text
xw[n] = x[n] * w[n]
X[k] = sum(xw[n] * exp(-j * 2 * pi * k * n / N))
```

The summation runs over the original observation from `n = 0` to `N - 1`. The forward transform is unnormalized; the sign in the exponent is negative. The transform operates independently along the last axis and retains only the nonnegative-frequency coefficients. Coefficients have dtype `complex128` and retain magnitude and phase.

### Spectrum result

`compute_spectrum()` returns a lightweight frozen dataclass, `Spectrum`, with the following fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `coefficients` | `NDArray[np.complex128]` | Unnormalized one-sided DFT coefficients |
| `sample_rate` | `int` | Original sample rate in Hertz |
| `num_samples` | `int` | Original sample count, before windowing |
| `window` | `Literal["rectangular", "hann"]` | Window used in the analysis |
| `window_sum` | `float` | Sum of the window coefficients |

Derived properties:

| Property | Return value |
| --- | --- |
| `frequencies` | Shared `float64` frequency axis of shape `(K,)` |
| `bin_spacing` | Python float, `sample_rate / num_samples` |
| `coherent_gain` | Python float, `window_sum / num_samples` |

Frequency coordinates are derived from metadata rather than stored redundantly. Modifying a separately returned frequency array must not alter the analysis or subsequent frequency coordinates.

The result is a snapshot: it does not share mutable input signal storage, and modifying the original input after analysis must not change the coefficients. Frozen fields prevent accidental metadata reassignment; the coefficient array is marked read-only to discourage accidental in-place edits. Neither mechanism is a guarantee of absolute immutability against deliberate manipulation. The dataclass disables generated field-wise equality (`eq=False`); compare metadata and coefficient arrays explicitly when validating equivalent spectra.

Instances returned by `compute_spectrum()` are the supported inputs to downstream spectrum functions. Direct construction of arbitrary `Spectrum` objects and modification of internal array flags are not supported workflows in M003. A custom signal container is not introduced.

## 5. Windows

The same window is applied independently to every channel before the forward transform. Window values use double precision. Windowing does not change the observation length and must not mutate the input array.

The supported definitions for `n = 0, ..., N - 1` are:

### Rectangular (default)

```text
w[n] = 1
W = sum(w[n]) = N
Gc = W / N = 1
```

This is an unweighted observation and is especially useful for coherently sampled reference signals.

### Periodic Hann

```text
w[n] = 0.5 - 0.5 * cos(2 * pi * n / N)
W = sum(w[n]) = N / 2  (N >= 2, in exact arithmetic)
Gc = W / N = 0.5
```

The implementation uses the periodic definition, not the symmetric form with denominator `N - 1`. A one-sample periodic Hann observation is invalid because the defined window has zero sum.

The stored `window_sum` is the actual double-precision sum used for normalization. It must be positive and finite. The coherent gain is the arithmetic mean of the window.

A window changes the spectral response of the observation. A Hann window reduces distant leakage compared with a rectangular observation but broadens the main lobe. Window coherent-gain correction restores the appropriate scaling for isolated, sufficiently separated, coherently sampled components. It does not eliminate spectral leakage, resolve overlapping lobes, or correct the amplitude error of arbitrary off-bin sinusoids.

## 6. Normalized One-Sided Amplitude

Raw coefficient magnitudes depend on the observation length and the applied window. `amplitude_spectrum()` derives a linear line-amplitude spectrum in the same nominal amplitude convention used by M001 and M002.

Using `W = sum(w[n])`, the per-bin normalization is:

```text
A[0] = abs(X[0]) / W

A[k] = 2 * abs(X[k]) / W
    for ordinary positive-frequency bins

A[N/2] = abs(X[N/2]) / W
    only when N is even
```

The factor of two accounts for the corresponding negative-frequency component of a real signal. DC has no distinct negative-frequency counterpart. The same is true of Nyquist for even-length transforms. When `N` is odd, the last positive-frequency bin receives the factor of two. For `N = 1` only the DC rule applies.

Results are nonnegative `float64` arrays with the same shape as the coefficients. No sign or phase information is implied by the amplitude values. The underlying complex coefficients remain available.

For an isolated, coherently sampled sinusoid at an ordinary positive-frequency bin, a rectangular observation yields that sinusoid's linear peak amplitude at the corresponding bin. For the periodic Hann window, coherent-gain correction yields the same peak amplitude when the positive- and negative-frequency window responses do not overlap at the measurement bin. For very short observations, bins close to DC or Nyquist, overlapping components, or off-bin signals, a bin amplitude need not equal a sinusoid's true peak amplitude.

For DC and even-length Nyquist, the amplitude convention refers to the actual sampled constant or alternating sequence. It cannot recover phase-dependent continuous-time amplitudes from samples that do not contain that information.

Examples (rectangular observations):

| Signal | Expected amplitude spectrum |
| --- | --- |
| Constant 0.5 | DC amplitude 0.5, all other bins zero |
| Unit impulse, N samples | DC amplitude 1/N; ordinary bins 2/N; Nyquist, if present, 1/N |
| Bin-aligned sinusoid with peak amplitude 0.5 at an interior bin | Amplitude 0.5 at the corresponding bin, other bins zero within tolerance |
| Even-length alternating sequence with magnitude 0.5 | Nyquist amplitude 0.5, other bins zero |
| Silence | All bin amplitudes zero |

The amplitude spectrum is not an RMS, power, power spectral density, or true-peak spectrum. Squaring the normalized one-sided amplitudes and summing them is not in general equivalent to time-domain signal energy.

Convert linear amplitudes to decibels using `amplitude_to_db()`. Exact zero maps to negative infinity; small nonzero coefficients remain finite in decibels, subject to the numerical contract. Numerical tolerances are for validation, not implicit spectral floors or thresholding.

## 7. Harmonic Measurements

The initial harmonic measurement function intentionally supports controlled, coherently sampled comparisons rather than arbitrary fundamental estimation.

The caller supplies a positive, finite fundamental frequency in Hertz and a positive integral `max_harmonic`. The maximum is inclusive, and order 1 is the fundamental. DC is not a harmonic. Boolean numeric inputs are rejected.

Only spectra produced with the rectangular window are supported by this initial function. The public amplitude spectrum remains available for either window.

### Bin alignment and valid range

Compute the fractional bin location of the requested fundamental:

```text
b = (fundamental_frequency / fs) * N
k0 = nearest_integer(b)
```

The fundamental must correspond to a positive integer bin `k0`, and its frequency must lie strictly below Nyquist. Reject an off-bin request rather than silently rounding it to a different measured component.

Allow only a floating-point roundoff tolerance for alignment, expressed in bin units:

```text
epsilon = machine_epsilon_float64
abs(b - k0) <= 8 * epsilon * max(1, abs(b))
```

This tolerance handles representation and arithmetic error, not frequency estimation error. It is not a peak-search bandwidth or a user-adjustable frequency tolerance. A request with a rounded bin of zero remains invalid.

Once the fundamental bin is validated, derive harmonic bin indices from exact integers:

```text
k[h] = h * k0,  h = 1, ..., max_harmonic
```

All requested harmonics must be strictly below Nyquist. The equivalent integer check for the highest requested harmonic is:

```text
2 * max_harmonic * k0 < N
```

An out-of-band request raises `ValueError` rather than truncating the result. Even-length Nyquist is available through `amplitude_spectrum()` but is deliberately excluded from initial harmonic measurements. Odd-length last bins remain eligible if the integer bound is satisfied.

### Return values

Return normalized linear amplitudes at the selected bins, in increasing harmonic order. Let `H = max_harmonic`:

| Input coefficient shape | Harmonic result shape |
| --- | --- |
| `(K,)` | `(H,)` |
| `(1, K)` | `(1, H)` |
| `(C, K)` | `(C, H)` |

The result has dtype `float64`, including when `H = 1`. No channel is aggregated. A silent channel returns zero at all requested harmonics. The function does not divide by fundamental amplitude; a zero fundamental is a valid measured amplitude.

An unsupported spectrum type or invalid argument type raises `TypeError`. Nonfinite or out-of-range fundamental frequencies, invalid harmonic counts, unsupported windows, non-bin-aligned frequencies, and out-of-band harmonic requests raise `ValueError`.

Bin alignment establishes the measurement locations only. It cannot guarantee that the underlying observation contains solely coherent components, or that unrelated components do not contribute to the same bins. Off-bin estimation, band integration, interpolation, harmonic ratios, THD, and automatic fundamental detection are deferred.

## 8. Numerical Precision and Stability

Spectral calculations use double-precision arithmetic, with `complex128` coefficients and `float64` real-valued outputs. The implementation validates finite inputs before the FFT and checks the resulting complex coefficients for nonfinite real or imaginary parts.

An overflowing numeric conversion, raw coefficient, or required spectral output raises `FloatingPointError` rather than silently returning an unintended nonfinite result. An overflowing element in any channel fails the operation. FFT rounding errors and underflow are permitted.

Unnormalized coefficients are a required part of the public result. They may overflow for unusually large finite inputs even when a normalized amplitude would be representable. The FFT implementation may also encounter intermediate overflow. The contract does not promise recovery from such numerical failures, even if the exact mathematical coefficients would be representable.

When calculating amplitudes from representable coefficients, the implementation divides the real and imaginary components by the appropriate window-sum divisor before computing their magnitude with `np.hypot()`. This avoids unnecessary intermediate overflow from taking the magnitude of the unscaled complex coefficient or doubling it before normalization. Exact representability and uniform relative accuracy are not guaranteed at extreme floating-point ranges.

The module must not mutate input arrays, silently clip amplitudes, apply a numerical magnitude floor, or replace small valid coefficients with zero.

## 9. Validation Strategy

The test suite uses analytically predictable signals, including the M001 generators and manually constructed arrays. It covers the following:

- Frequency coordinate count, ordering, units, and endpoint handling for even and odd lengths, including a single sample.
- Correct forward-transform sign and raw complex coefficients for analytically known signals. A unit impulse at sample zero gives unit complex coefficients at all retained bins; a shifted impulse tests phase.
- Channel independence, return dimensions, double-precision computation, nonmutation, supported array layouts, input validation, and Spectrum metadata consistency.
- Amplitude normalization for DC, ordinary bins, even-length Nyquist, odd-length final bins, impulses, silence, and coherently sampled sinusoids at multiple observation lengths.
- Rectangular and periodic Hann window definitions and coherent gains; Hann amplitude recovery for an isolated bin-aligned tone sufficiently separated from DC and Nyquist.
- Frequency and harmonic validation, including near-bin roundoff, clearly off-bin fundamentals, zero and invalid frequencies, invalid counts, odd/even upper-bin boundaries, and unsupported windows.
- Harmonic order, result shape, mixed silent and nonsilent channels, and analytical amplitudes of a constructed harmonic signal.
- Rejection of nonfinite transform results and selected numerical range failures.
- Relationships between time-domain and frequency-domain measurements.

### Parseval consistency

For the unnormalized DFT convention, Parseval's identity gives an integration check against M002's `signal_energy()`. Using the retained complex coefficients:

```text
energy(xw) = (1/N) * sum(m[k] * abs(X[k])**2)
```

Here, `m[k] = 1` for DC and, when present, Nyquist; `m[k] = 2` for all other retained bins. The sum is taken independently over the last axis.

For a rectangular window, `xw` equals the original input. For a Hann observation, the identity describes the energy of the windowed samples, not the original signal. This test uses representable reference signals and raw complex coefficients; it does not require a new spectral energy API.

### Controlled nonlinear comparison

The integration tests extend the M002 peak-matched saturation experiment using a coherently sampled input. They compare the fundamental and selected harmonic amplitudes before and after processing, with a rectangular observation and all requested harmonics strictly below Nyquist.

For an odd-symmetric, memoryless nonlinearity applied to a suitable symmetric sinusoid, the processed spectrum provides a controlled example of odd harmonic generation. Numerical residue, sampling, aliasing, and the chosen observation constrain interpretation. This example demonstrates the measurement workflow; it does not introduce a reusable saturation algorithm or promise an alias-free transform.

A complementary quadratic transformation of the same sinusoid validates the expected signed DC offset and second-harmonic amplitude. The tests use analytical expectations and justified absolute and relative tolerances rather than interpreting nonzero floating-point residue as distortion.

## 10. Public Interfaces and Evolution

The M003 public interface names and parameter conventions are:

```text
frequency_axis(*, sample_rate: int, num_samples: int)
    -> NDArray[float64]

compute_spectrum(signal, *, sample_rate: int, window: "rectangular" | "hann" = "rectangular")
    -> Spectrum

amplitude_spectrum(spectrum: Spectrum)
    -> NDArray[float64]

harmonic_amplitudes(spectrum: Spectrum, *, fundamental_frequency: float, max_harmonic: int)
    -> NDArray[float64]
```

See the [Spectral Analysis API](api/spectrum.md) for the implemented callable signatures, parameter definitions, return values, and usage examples. These shared conventions define the contract.

Future milestones may extend this representation with explicit FFT length, additional windows, power measurements, off-bin amplitude estimators, distortion metrics, and time-frequency analysis. Such changes must remain explicit, preserve existing conventions where practical, and be documented with corresponding tests.
