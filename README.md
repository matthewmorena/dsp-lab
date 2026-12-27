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

### Spectral and harmonic analysis

The `dsp_lab.spectrum` module provides:

- One-sided FFT frequency coordinates and complex spectra with analysis metadata.
- Rectangular and periodic Hann analysis windows.
- Normalized linear amplitude spectra with coherent-gain correction.
- Harmonic amplitude measurements for a known, bin-aligned fundamental using rectangular spectra.

Spectral analysis follows the same signal input conventions as time-domain measurements. It preserves channel layout, uses double-precision calculations, and retains the original observation length and sample rate. The raw complex coefficients remain available for further analysis.

## Quick Start

Generate a sine wave and compare time-domain and harmonic measurements before and after a peak-matched nonlinear transformation:

```python
import numpy as np

from dsp_lab.metrics import crest_factor, peak_amplitude, rms_amplitude
from dsp_lab.signals import sine
from dsp_lab.spectrum import compute_spectrum, harmonic_amplitudes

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
    spectrum = compute_spectrum(signal, sample_rate=48000)
    harmonics = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=1000.0,
        max_harmonic=5,
    )

    print(
        f"{label}: "
        f"peak={peak_amplitude(signal):.4f}, "
        f"RMS={rms_amplitude(signal):.4f}, "
        f"crest={crest_factor(signal, unit='db'):.2f} dB"
    )
    print("  Harmonic amplitudes (H1-H5):", np.round(harmonics, 4))
```

Expected output (rounded):

```text
Original: peak=0.5000, RMS=0.3536, crest=3.01 dB
  Harmonic amplitudes (H1-H5): [0.5 0.  0.  0.  0. ]
Processed: peak=0.5000, RMS=0.4161, crest=1.60 dB
  Harmonic amplitudes (H1-H5): [0.5798 0.     0.0979 0.     0.0223]
```

The processed signal has the same sample peak amplitude, greater RMS amplitude, and lower crest factor. The harmonic measurements also show the increase in fundamental amplitude and the appearance of third- and fifth-harmonic content. The chosen sine wave completes an integer number of periods in the observation, so the fundamental and requested harmonics align with the FFT bins.

These measurements describe the sampled signals and do not establish that processing is alias-free, quantify perceptual loudness, or demonstrate preservation of musical dynamics. Values rounded to zero in the displayed output may contain small numerical residue.

The waveshaping expression is an illustrative NumPy operation, not a DSP Lab saturation processor.

See the [Signal Generation API](docs/api/signals.md), [Signal Measurement API](docs/api/metrics.md), and [Spectral Analysis API](docs/api/spectrum.md) for parameter definitions, conventions, and additional examples.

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
- [Spectral Conventions](docs/spectral_conventions.md) — FFT, windowing, amplitude normalization, and harmonic measurement conventions.
- [Spectral Analysis API](docs/api/spectrum.md) — Public spectral and harmonic analysis functions and usage examples.
