# Design

## Purpose

DSP Lab is a reusable, offline audio DSP experimentation and validation library.

It provides infrastructure for investigating signal processing algorithms without coupling research workflows to the real-time constraints or implementation details of a particular audio application.

## Design Principles

### Reusability

Library functionality should be independent of individual audio plugins. Project-specific algorithms and experiments should generally reside in their respective project repositories.

### Numerical Correctness

Signal generation and measurement functions should have explicit mathematical definitions, documented assumptions, and automated tests using analytically predictable inputs wherever possible.

### Reproducibility

Experiments should support deterministic inputs, explicit configuration, controlled randomness, and repeatable measurements.

### Composability

Library functions should be independently useful and easily combined into larger experimentation workflows.

### Minimal Abstraction

Existing scientific computing functionality should be reused wherever appropriate. DSP Lab should focus on audio-specific conventions, measurements, validation, and workflows rather than duplicating established numerical libraries.

### Separation of Research and Production

DSP Lab is intended for offline experimentation. It does not impose real-time processing guarantees and should not become a runtime dependency of production audio plugins.

## Initial Architecture

The project uses a standard Python `src` package layout.

Functionality will be introduced incrementally as concrete research requirements emerge.

Planned areas of responsibility include:

- Signal generation
- Audio signal measurements
- Spectral and harmonic analysis
- Visualization
- Nonlinear distortion analysis
- Experiment orchestration
- Numerical reference fixture generation

## Foundational Signal Conventions

DSP Lab uses a functional, array-oriented approach to audio signal representation and numerical computation.

The foundational conventions governing signal layout, numerical precision, amplitude representation, sample rates, discrete-time indexing, validation, and mutability are defined in [Signal Conventions](signal_conventions.md).

These conventions serve as the shared contract for all signal generation, processing, and analysis modules.

## Foundational Measurement Conventions

DSP Lab provides mathematically defined, channel-independent signal measurements for offline audio DSP experimentation and numerical validation.

The conventions governing measurement definitions, channel behavior, return types, amplitude level conversions, numerical stability, and undefined measurement results are defined in [Measurement Conventions](measurement_conventions.md).

These conventions supplement the foundational signal representation contract and serve as the basis for subsequent measurement and analysis modules.

## Foundational Spectral Conventions

DSP Lab retains unnormalized one-sided complex FFT coefficients together with the metadata needed to interpret them. Normalized amplitude and harmonic measurements are derived from this representation without repeating the transform.

The conventions governing frequency coordinates, window definitions, coherent gain, amplitude normalization, harmonic alignment, and numerical precision are defined in [Spectral Conventions](spectral_conventions.md).

These conventions build on the foundational signal and measurement contracts, preserving channel independence and enabling consistent comparisons between time-domain and frequency-domain measurements.

## Visualization Conventions

DSP Lab provides an optional Matplotlib-based visualization layer for inspecting time-domain signals, normalized amplitude spectra, and static nonlinear transfer curves.

Visualization consumes the existing numerical results rather than implementing independent coordinate generation, Fourier transforms, amplitude normalization, or level conversions. Display-specific transformations, such as the decibel floor, are isolated from numerical measurements and do not modify the underlying inputs or analysis results.

Plotting functions support composition through caller-provided Matplotlib axes. DSP Lab is responsible for representing the supplied data consistently; figure presentation, layout, styling, and export remain caller responsibilities. Matplotlib is an optional dependency, keeping the numerical core independent of plotting infrastructure.

The visualization contract is defined in [Visualization Conventions](visualization_conventions.md). The public interfaces and usage examples are documented in the [Visualization API](api/visualization.md).
