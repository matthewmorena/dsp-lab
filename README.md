# DSP Lab

A Python toolkit for audio digital signal processing experimentation, analysis, and validation.

## Overview

DSP Lab provides reusable infrastructure for researching, prototyping, measuring, and validating audio DSP algorithms.

The project is intended to support the development of audio software, including real-time audio plugins, by providing a consistent offline environment for controlled experimentation and numerical analysis.

## Project Goals

- Provide deterministic and configurable audio signal generation.
- Establish reliable audio measurement and spectral analysis utilities.
- Support reproducible DSP experiments and algorithm comparisons.
- Provide convenient visualization of signals and processing behavior.
- Facilitate validation of production DSP implementations against numerical reference models.
- Remain independent of any particular audio plugin or processing algorithm.

## Development Status

DSP Lab is currently in early development. Its public API and architecture are subject to change.

## Current Capabilities

DSP Lab currently provides deterministic signal generation utilities:

- Discrete-time sample coordinates.
- Sinusoidal signals with configurable frequency,
  amplitude, and phase.
- Zero-valued signals.
- Discrete impulses with configurable position and
  signed amplitude.

All generators follow the library's shared signal representation and numerical conventions.

## Quick Start

```python
import numpy as np

from dsp_lab.signals import sine, time_axis

sample_rate = 48000
duration = 0.1

t = time_axis(
    sample_rate=sample_rate,
    duration=duration,
)

x = sine(
    frequency=1000.0,
    sample_rate=sample_rate,
    duration=duration,
    amplitude=0.5,
)

# Example nonlinear processing using NumPy
y = np.tanh(3.0 * x)
```

See the [Signal Generation API](docs/api/signals.md) for parameter definitions, conventions, and additional examples.

## Development Setup

Requires Python 3.12 or newer.

Create and activate a virtual environment, then install the package with its development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Development Commands

```bash
# Run tests
python -m pytest

# Lint source code
ruff check .

# Check formatting
ruff format --check .

# Format source code
ruff format .

# Build package distributions
python -m build
```

## Documentation

- [Design](docs/design.md) — Architecture and engineering principles.
- [Roadmap](docs/roadmap.md) — Planned development milestones.
- [Signal Conventions](docs/signal_conventions.md) — Foundational signal representation and numerical conventions.
- [Signal Generation API](docs/api/signals.md) — Public signal generation functions and usage examples.
- [Measurement Conventions](docs/measurement_conventions.md) — Mathematical definitions and numerical conventions for signal measurements.