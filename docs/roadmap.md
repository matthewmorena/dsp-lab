# Roadmap

The roadmap describes the planned development of DSP Lab. Milestone scope and ordering may evolve according to the requirements of consuming DSP projects.

## M000 — Project Foundation

**Status:** In progress

- [X] Initialize Git repository.
- [X] Establish Python package structure.
- [X] Configure package metadata and build system.
- [X] Establish virtual environment and editable installation.
- [X] Configure pytest.
- [X] Configure linting and formatting.
- [X] Establish continuous integration.
- [X] Validate package installation and distribution builds.
- [X] Establish initial documentation.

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

**Status:** In progress

Establish foundational time-domain signal measurements
and amplitude level conversions for controlled audio DSP
experimentation and numerical validation.

### Scope

- [X] Define and document measurement conventions.
- [X] Establish multichannel measurement and return-shape conventions.
- [ ] Implement signal array validation.
- [ ] Implement amplitude-to-decibel conversion.
- [ ] Implement decibel-to-amplitude conversion.
- [ ] Implement sample peak amplitude measurement.
- [ ] Implement DC offset measurement.
- [ ] Implement discrete-time signal energy measurement.
- [ ] Implement mean square measurement.
- [ ] Implement RMS amplitude measurement.
- [ ] Implement crest factor measurement.
- [ ] Validate analytical measurement properties.
- [ ] Validate multichannel behavior and input handling.
- [ ] Validate numerical precision and edge cases.
- [ ] Demonstrate measurements in a controlled signal processing comparison.
- [ ] Document public APIs and usage examples.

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