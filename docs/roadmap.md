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

**Status:** Planned

Establish consistent FFT conventions, spectral normalization, frequency analysis, and harmonic measurements.

## M004 — Visualization

**Status:** Planned

Provide reusable visualization utilities for waveforms, amplitude spectra, and nonlinear transfer functions.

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
