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

**Status:** In progress

Establish foundational signal representation conventions
and deterministic signal generation utilities.

### Scope

- [x] Define and document foundational signal conventions.
- [ ] Add NumPy as a runtime dependency.
- [ ] Implement shared sample count resolution.
- [ ] Implement discrete-time axis generation.
- [ ] Implement sinusoidal signal generation.
- [ ] Implement silence generation.
- [ ] Implement impulse generation.
- [ ] Validate analytical signal properties.
- [ ] Validate parameter handling and edge cases.
- [ ] Document public APIs and usage examples.

### Out of Scope

- Stochastic signal generation.
- Frequency sweeps.
- Multitone signal generation.
- Synthetic transient generation.
- Audio file I/O.
- Custom audio signal containers.
- Spectral analysis and signal measurements.

## M002 — Fundamental Signal Measurements

**Status:** Planned

Implement foundational measurements including sample peak, RMS, decibel conversion, and crest factor.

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