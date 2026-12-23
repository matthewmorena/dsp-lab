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

### Signal generation

The `dsp_lab.signals` module provides deterministic generators:

- Discrete-time sample coordinates (`time_axis()`).
- Sinusoidal signals with configurable frequency, amplitude, and phase (`sine()`).
- Zero-valued signals (`silence()`).
- Discrete impulses with configurable position and signed amplitude (`impulse()`).

### Fundamental signal measurements

The `dsp_lab.metrics` module provides:

- Sample peak amplitude and DC offset.
- Discrete-time energy, mean square, and RMS amplitude.
- Linear and decibel crest factor.
- Element-wise amplitude and decibel conversions.

Signal measurements accept finite `float32` and `float64` NumPy arrays, with time along the last axis. Multichannel buffers are measured independently per channel. All measurements use double-precision arithmetic and do not modify input arrays.

These measurements describe discrete sample values, not reconstructed true peak or perceptual loudness.

## Quick Start

Generate a sine wave and compare its original and processed measurements after a peak-matched nonlinear transformation:

```python
import numpy as np

from dsp_lab.metrics import crest_factor, peak_amplitude, rms_amplitude
from dsp_lab.signals import sine

x = sine(
    frequency=1000.0,
    sample_rate=48000,
    duration=0.1,
    amplitude=0.5,
)

# Example peak-matched saturation using NumPy.
# This example assumes a nonzero input signal.
peak = peak_amplitude(x)
drive = 2.0
y = peak * np.tanh(drive * x / peak) / np.tanh(drive)

for label, signal in [("Original", x), ("Processed", y)]:
    print(
        f"{label}: "
        f"peak={peak_amplitude(signal):.4f}, "
        f"RMS={rms_amplitude(signal):.4f}, "
        f"crest={crest_factor(signal, unit='db'):.2f} dB"
    )
```

Expected output (rounded):

```text
Original: peak=0.5000, RMS=0.3536, crest=3.01 dB
Processed: peak=0.5000, RMS=0.4161, crest=1.60 dB
```

The processed signal has the same sample peak amplitude, greater RMS amplitude, and lower crest factor. This demonstrates how the measurements can describe the effect of nonlinear processing. It does not quantify perceived loudness, harmonic distortion, or preservation of musical dynamics.

The waveshaping expression is an illustrative NumPy operation, not a DSP Lab saturation processor.

See the [Signal Generation API](docs/api/signals.md) and [Signal Measurement API](docs/api/metrics.md) for parameter definitions, conventions, and additional examples.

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
- [Signal Measurement API](docs/api/metrics.md) — Public time-domain measurement and level conversion functions with usage examples.
