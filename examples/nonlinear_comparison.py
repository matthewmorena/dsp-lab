"""Compare linear and nonlinear signals at matched sample peak."""

import numpy as np
from matplotlib import pyplot as plt
from numpy.typing import NDArray

from dsp_lab.metrics import (
    crest_factor,
    peak_amplitude,
    rms_amplitude,
)
from dsp_lab.signals import sine
from dsp_lab.spectrum import (
    compute_spectrum,
    harmonic_amplitudes,
)
from dsp_lab.visualization import (
    plot_amplitude_spectrum,
    plot_transfer_function,
    plot_waveform,
)


def peak_matched_tanh(
    values: NDArray[np.float64],
    *,
    peak: float,
    drive: float,
) -> NDArray[np.float64]:
    """Evaluate the illustrative peak-matched tanh curve."""
    return peak * np.tanh(drive * values / peak) / np.tanh(drive)


def main() -> None:
    sample_rate = 48000
    frequency = 1000
    duration = 0.1
    peak = 0.5
    drive = 2.0

    original = sine(
        frequency=frequency,
        sample_rate=sample_rate,
        duration=duration,
        amplitude=peak,
    )

    processed = peak_matched_tanh(
        original,
        peak=peak,
        drive=drive,
    )

    original_spectrum = compute_spectrum(
        original,
        sample_rate=sample_rate,
    )

    processed_spectrum = compute_spectrum(
        processed,
        sample_rate=sample_rate,
    )

    transfer_inputs = np.linspace(-peak, peak, 1001)

    transfer_outputs = peak_matched_tanh(
        transfer_inputs,
        peak=peak,
        drive=drive,
    )

    print(f"{'Measurement':<24}{'Original':>12}{'Processed':>12}")

    print(
        f"{'Sample peak':<24}"
        f"{peak_amplitude(original):>12.4f}"
        f"{peak_amplitude(processed):>12.4f}"
    )

    print(
        f"{'RMS amplitude':<24}"
        f"{rms_amplitude(original):>12.4f}"
        f"{rms_amplitude(processed):>12.4f}"
    )

    print(
        f"{'Crest factor (dB)':<24}"
        f"{crest_factor(original, unit='db'):>12.4f}"
        f"{crest_factor(processed, unit='db'):>12.4f}"
    )

    original_harmonics = harmonic_amplitudes(
        original_spectrum,
        fundamental_frequency=frequency,
        max_harmonic=5,
    )

    processed_harmonics = harmonic_amplitudes(
        processed_spectrum,
        fundamental_frequency=frequency,
        max_harmonic=5,
    )

    print()

    for order, (before, after) in enumerate(
        zip(original_harmonics, processed_harmonics, strict=True),
        start=1,
    ):
        print(f"{f'H{order} amplitude':<24}{before:>12.4f}{after:>12.4f}")

    fig, axes = plt.subplot_mosaic(
        [
            ["waveform", "transfer"],
            ["spectrum", "spectrum"],
        ],
        figsize=(12, 7),
        layout="constrained",
    )

    fig.suptitle("Peak-matched nonlinear comparison")

    waveform_ax = axes["waveform"]

    plot_waveform(
        original,
        sample_rate=sample_rate,
        ax=waveform_ax,
    )
    waveform_ax.lines[-1].set_label("Original")

    plot_waveform(
        processed,
        sample_rate=sample_rate,
        ax=waveform_ax,
    )
    waveform_ax.lines[-1].set_label("Processed")

    waveform_ax.set_title("Waveform comparison")
    waveform_ax.set_xlim(0.0, 0.003)
    waveform_ax.legend()

    transfer_ax = axes["transfer"]

    transfer_ax.plot(
        transfer_inputs,
        transfer_inputs,
        linestyle="--",
        label="Unity",
    )

    plot_transfer_function(
        transfer_inputs,
        transfer_outputs,
        ax=transfer_ax,
    )
    transfer_ax.lines[-1].set_label("Tanh")

    transfer_ax.set_title("Static transfer curve")
    transfer_ax.set_aspect("equal", adjustable="box")
    transfer_ax.legend()

    spectrum_ax = axes["spectrum"]

    plot_amplitude_spectrum(
        original_spectrum,
        unit="db",
        ax=spectrum_ax,
    )
    spectrum_ax.lines[-1].set_label("Original")

    plot_amplitude_spectrum(
        processed_spectrum,
        unit="db",
        ax=spectrum_ax,
    )
    spectrum_ax.lines[-1].set_label("Processed")

    spectrum_ax.set_title("Amplitude spectrum comparison")
    spectrum_ax.legend()

    plt.show()

if __name__ == "__main__":
    main()