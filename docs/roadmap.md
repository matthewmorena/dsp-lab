# Roadmap

The roadmap describes the planned development of DSP Lab. Milestone scope and ordering may evolve according to the requirements of consuming DSP projects.

## M000 — Project Foundation

**Status:** Completed

- [x] Initialize Git repository.
- [x] Establish Python package structure.
- [x] Configure package metadata and build system.
- [x] Establish virtual environment and editable installation.
- [x] Configure pytest.
- [x] Configure linting and formatting.
- [x] Establish continuous integration.
- [x] Validate package installation and distribution builds.
- [x] Establish initial documentation.

## M001 — Signal Generation

**Status:** Completed

Establish foundational signal representation conventions
and deterministic signal generation utilities.

### Scope

- [x] Define and document foundational signal conventions.
- [x] Add NumPy as a runtime dependency.
- [x] Implement shared sample count resolution.
- [x] Implement discrete-time axis generation.
- [x] Implement sinusoidal signal generation.
- [x] Implement silence generation.
- [x] Implement impulse generation.
- [x] Validate analytical signal properties.
- [x] Validate parameter handling and edge cases.
- [x] Document public APIs and usage examples.

### Out of Scope

- Stochastic signal generation.
- Frequency sweeps.
- Multitone signal generation.
- Synthetic transient generation.
- Audio file I/O.
- Custom audio signal containers.
- Spectral analysis and signal measurements.

## M002 — Fundamental Signal Measurements

**Status:** Completed

Establish foundational time-domain signal measurements
and amplitude level conversions for controlled audio DSP
experimentation and numerical validation.

### Scope

- [x] Define and document measurement conventions.
- [x] Establish multichannel measurement and return-shape conventions.
- [x] Implement signal array validation.
- [x] Implement amplitude-to-decibel conversion.
- [x] Implement decibel-to-amplitude conversion.
- [x] Implement sample peak amplitude measurement.
- [x] Implement DC offset measurement.
- [x] Implement discrete-time signal energy measurement.
- [x] Implement mean square measurement.
- [x] Implement RMS amplitude measurement.
- [x] Implement crest factor measurement.
- [x] Validate analytical measurement properties.
- [x] Validate multichannel behavior and input handling.
- [x] Validate numerical precision and edge cases.
- [x] Demonstrate measurements in a controlled signal processing comparison.
- [x] Document public APIs and usage examples.

### Acceptance Criteria

- Measurements follow documented mathematical definitions and signal conventions.
- Mono and multichannel inputs are handled consistently.
- Supported floating-point inputs are measured with appropriate numerical precision.
- Invalid inputs and undefined measurements have explicitly documented behavior.
- Measurement functions do not mutate input arrays.
- Analytical reference signals produce expected results within justified numerical tolerances.
- Automated tests, linting, formatting, package builds, and CI checks pass.

### Out of Scope

- FFT and spectral analysis.
- Harmonic distortion measurements.
- True peak estimation.
- Perceptual loudness and LUFS measurements.
- Windowed and time-varying measurements.
- Signal normalization and gain matching utilities.
- Visualization and plotting.
- Audio file I/O.

## M003 — Spectral and Harmonic Analysis

**Status:** Completed

Establish consistent FFT conventions, spectral normalization, frequency coordinates, and harmonic amplitude measurements.

### Scope

- [x] Define and document [spectral conventions](spectral_conventions.md).
- [x] Establish shared input validation and one-sided frequency coordinates.
- [x] Implement the structured spectrum result with analysis metadata.
- [x] Implement one-sided unnormalized complex FFT.
- [x] Implement normalized linear amplitude spectra, including DC, Nyquist, and odd-length handling.
- [x] Implement rectangular and periodic Hann windowing and coherent-gain correction.
- [x] Implement bin-aligned harmonic amplitude measurements for a known fundamental.
- [x] Validate analytical spectra, channel behavior, phase information, and numerical edge cases.
- [x] Validate time-domain and frequency-domain consistency using Parseval's identity.
- [x] Demonstrate harmonic measurements in a controlled nonlinear processing comparison.
- [x] Document [public spectral APIs and usage examples](api/spectrum.md).

### Acceptance Criteria

- Frequency coordinates and FFT coefficients follow the documented conventions for even and odd observation lengths.
- Mono and multichannel inputs retain their dimensionality and channel order; frequency is the last axis.
- The spectrum result retains the original sample count, sample rate, window identity, and window sum; derived coordinates remain consistent with that metadata.
- Complex128 coefficients and float64 measurements follow the documented precision, nonmutation, validation, and overflow policies.
- Normalized amplitudes correctly recover analytically predictable bin-aligned reference components with supported windows, including the distinct DC and Nyquist scaling rules.
- Harmonic measurements return the requested orders at validated bin-aligned frequencies, reject unsupported windows and off-bin or out-of-band requests, and preserve independent channel results.
- Parseval consistency and controlled nonlinear comparisons connect spectral analysis to the earlier signal generation and measurement modules.
- Automated tests, linting, formatting, package builds, and CI checks pass.

### Out of Scope

- Zero-padding and inverse FFT or signal reconstruction APIs.
- Additional windows and arbitrary user-supplied window arrays.
- Dedicated phase and phase unwrapping APIs.
- Automatic fundamental detection, off-bin amplitude estimation, interpolation, and harmonic band integration.
- Power spectra, power spectral density, and time-frequency analysis.
- Total harmonic distortion, THD+N, intermodulation distortion, and aliasing measurements.
- Visualization and plotting.
- Perceptual loudness and true peak.
- Reusable nonlinear processing algorithms.

## M004 — Visualization

**Status:** Completed

Provide reusable visualization utilities for waveforms, amplitude spectra, and nonlinear transfer functions.

### Scope

- [x] Define and document [visualization conventions](visualization_conventions.md).
- [x] Introduce Matplotlib as an optional visualization dependency.
- [x] Establish shared figure, axes, channel display, and headless testing conventions.
- [x] Implement waveform plotting using the existing signal and time-axis conventions.
- [x] Implement one-sided amplitude spectrum plotting in linear and decibel units, including a configurable decibel display floor.
- [x] Implement static nonlinear transfer function plotting from evaluated amplitude pairs.
- [x] Validate plotted coordinates, amplitude values, channel behavior, axes reuse, and invalid input handling.
- [x] Verify headless rendering and numerical core usage without visualization dependencies.
- [x] Demonstrate visualization in the [controlled nonlinear processing comparison](../examples/nonlinear_comparison.py).
- [x] Document [public visualization APIs and usage examples](api/visualization.md).

### Acceptance Criteria

- Waveform, amplitude spectrum, and transfer function utilities render independently and can be composed on caller-provided Matplotlib axes.
- Plotted coordinates, units, and values follow the established signal, measurement, and spectral conventions.
- Mono, explicit single-channel, and multichannel observations are displayed consistently, preserving channel independence and order.
- Spectrum plotting reuses existing spectral results and amplitude conversions without recomputing the FFT; the decibel display floor affects rendering only.
- Transfer function plotting preserves the supplied input/output pairs and rejects unsupported or invalid coordinates.
- Plotting does not mutate inputs or analysis results, implicitly normalize signals, control figure display or export, or modify global Matplotlib configuration.
- The numerical core remains installable and usable with NumPy alone; full visualization tests run with the optional plotting dependency in a headless environment.
- The controlled nonlinear processing example demonstrates the relationship between waveform shape, spectral content, static transfer behavior, and existing measurements.
- Automated tests, linting, formatting, package builds, and CI checks pass.

### Out of Scope

- Reusable nonlinear processing algorithms and implicit transfer function estimation from time-domain signals.
- Stateful transfer behavior, hysteresis, and trajectory plots.
- THD, THD+N, intermodulation distortion, and aliasing measurements.
- Spectrograms, phase plots, power spectra, and power spectral density.
- Dedicated logarithmic frequency plotting, interpolation, and off-bin spectrum estimation.
- Custom styling systems, interactive dashboards, real-time visualization, and large-signal rendering optimizations.
- Experiment orchestration, automatic reporting, and audio file I/O.

## M005 — Nonlinear Distortion Analysis

**Status:** Planned

Support the analysis of harmonic distortion, intermodulation distortion, and aliasing introduced by nonlinear processing.

## M006 — Reproducible Experiments

**Status:** Planned

Introduce utilities for parameter sweeps, structured experiment results, and algorithm comparisons.

## M007 — Loudness Analysis

**Status:** Planned

Support standardized loudness measurements, true peak estimation, and loudness-matched comparisons.

## M008 — Cross-Language Validation

**Status:** Planned

Establish conventions and utilities for generating deterministic numerical reference fixtures for production DSP implementations.

## M009 — Reporting and Benchmarking

**Status:** Planned

Provide structured measurement reports, experiment summaries, and performance evaluation utilities.
