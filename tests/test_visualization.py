"""Tests for visualization utilities."""

import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from dsp_lab.spectrum import amplitude_spectrum, compute_spectrum
from dsp_lab.visualization import (
    _resolve_axes,
    plot_amplitude_spectrum,
    plot_transfer_function,
    plot_waveform,
)


@pytest.fixture(autouse=True)
def close_figures():
    """Close figures after each visualization test."""
    yield
    plt.close("all")


def test_resolve_axes_creates_new_axes():
    ax = _resolve_axes(None)

    assert isinstance(ax, Axes)
    assert len(ax.figure.axes) == 1
    assert ax.figure.axes[0] is ax


def test_resolve_axes_creates_independent_figure():
    fig, existing_ax = plt.subplots()

    ax = _resolve_axes(None)

    assert ax is not existing_ax
    assert ax.figure is not fig


def test_resolve_axes_reuses_existing_axes():
    _, ax = plt.subplots()
    existing_figures = plt.get_fignums()

    result = _resolve_axes(ax)

    assert result is ax
    assert plt.get_fignums() == existing_figures


def test_resolve_axes_preserves_existing_content():
    _, ax = plt.subplots()
    (line,) = ax.plot([0.0, 1.0], [1.0, 0.0])
    ax.set_xlim(-1.0, 2.0)

    result = _resolve_axes(ax)

    assert len(result.lines) == 1
    assert result.lines[0] is line
    assert result.get_xlim() == (-1.0, 2.0)


@pytest.mark.parametrize(
    "ax",
    [False, 1, "invalid", object()],
)
def test_resolve_axes_rejects_invalid_type(ax):
    existing_figures = plt.get_fignums()

    with pytest.raises(TypeError):
        _resolve_axes(ax)

    assert plt.get_fignums() == existing_figures


def test_resolve_axes_rejects_figure():
    fig = plt.figure()

    with pytest.raises(TypeError):
        _resolve_axes(fig)


def test_plot_waveform_mono():
    signal = np.array([0.0, 0.5, -0.5, 0.0])

    ax = plot_waveform(signal, sample_rate=4)

    assert len(ax.lines) == 1

    line = ax.lines[0]

    np.testing.assert_array_equal(
        line.get_xdata(),
        [0.0, 0.25, 0.5, 0.75],
    )
    np.testing.assert_array_equal(
        line.get_ydata(),
        signal,
    )


def test_plot_waveform_axis_labels():
    ax = plot_waveform(
        np.zeros(4),
        sample_rate=48000,
    )

    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_ylabel() == "Amplitude (linear)"


def test_plot_waveform_explicit_single_channel():
    signal = np.array([[0.0, 0.5, -0.5]])

    ax = plot_waveform(signal, sample_rate=48000)

    assert len(ax.lines) == 1

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        signal[0],
    )

    assert ax.get_legend() is None


def test_plot_waveform_multichannel():
    signal = np.array(
        [
            [0.0, 0.5, -0.5],
            [0.0, 0.25, -0.25],
            [0.0, 0.75, -0.75],
        ]
    )

    ax = plot_waveform(signal, sample_rate=48000)

    assert len(ax.lines) == 3

    for index, line in enumerate(ax.lines):
        np.testing.assert_array_equal(
            line.get_ydata(),
            signal[index],
        )

        np.testing.assert_array_equal(
            line.get_xdata(),
            np.arange(3) / 48000,
        )

        assert line.get_label() == f"Channel {index + 1}"

    legend = ax.get_legend()

    assert legend is not None
    assert [text.get_text() for text in legend.get_texts()] == [
        "Channel 1",
        "Channel 2",
        "Channel 3",
    ]


def test_plot_waveform_preserves_amplitudes():
    signal = np.array([-2.0, -1.0, 0.5, 1.0, 2.0])

    ax = plot_waveform(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        signal,
    )


def test_plot_waveform_single_sample():
    signal = np.array([0.5])

    ax = plot_waveform(signal, sample_rate=48000)

    line = ax.lines[0]

    np.testing.assert_array_equal(line.get_xdata(), [0.0])
    np.testing.assert_array_equal(line.get_ydata(), [0.5])

    assert line.get_marker() == "o"


def test_plot_waveform_reuses_axes():
    _, ax = plt.subplots()

    (existing_line,) = ax.plot(
        [0.0, 1.0],
        [1.0, 0.0],
    )

    ax.set_xlim(0.0, 0.5)

    result = plot_waveform(
        np.zeros(4),
        sample_rate=48000,
        ax=ax,
    )

    assert result is ax
    assert len(ax.lines) == 2
    assert ax.lines[0] is existing_line
    assert ax.get_xlim() == (0.0, 0.5)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plot_waveform_supported_dtypes(dtype):
    signal = np.array([0.0, 0.1, -0.4, 0.7], dtype=dtype)

    ax = plot_waveform(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        signal.astype(np.float64),
    )


def test_plot_waveform_read_only_noncontiguous_signal():
    base = np.arange(16, dtype=np.float32).reshape(2, 8)
    signal = base[:, ::2]

    signal.setflags(write=False)

    assert not signal.flags.c_contiguous
    assert not signal.flags.writeable

    ax = plot_waveform(signal, sample_rate=48000)

    assert len(ax.lines) == 2

    for index, line in enumerate(ax.lines):
        np.testing.assert_array_equal(
            line.get_ydata(),
            signal[index],
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plot_waveform_non_native_byte_order(dtype):
    swapped_dtype = np.dtype(dtype).newbyteorder("S")

    signal = np.array(
        [0.0, 0.5, -0.5],
        dtype=swapped_dtype,
    )

    assert not signal.dtype.isnative

    ax = plot_waveform(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        signal,
    )


@pytest.mark.parametrize("amplitude", [0.0, -0.25, 0.5])
def test_plot_waveform_constant_signal(amplitude):
    signal = np.full(5, amplitude)

    ax = plot_waveform(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        signal,
    )


def test_plot_waveform_numpy_integer_sample_rate():
    signal = np.zeros(4)

    ax = plot_waveform(
        signal,
        sample_rate=np.int64(4),
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        [0.0, 0.25, 0.5, 0.75],
    )


def test_plot_waveform_does_not_mutate_input():
    signal = np.array(
        [
            [0.0, 0.5, -0.5],
            [0.0, 2.0, -2.0],
        ]
    )

    original = signal.copy()

    plot_waveform(signal, sample_rate=48000)

    np.testing.assert_array_equal(signal, original)


@pytest.mark.parametrize(
    "signal, exception",
    [
        pytest.param(
            [0.0, 0.5],
            TypeError,
            id="list",
        ),
        pytest.param(
            np.array([0, 1]),
            TypeError,
            id="integer-dtype",
        ),
        pytest.param(
            np.array([0.0], dtype=np.float16),
            TypeError,
            id="float16-dtype",
        ),
        pytest.param(
            np.array([1.0 + 0.0j]),
            TypeError,
            id="complex-dtype",
        ),
        pytest.param(
            np.ma.array([0.0, 0.5]),
            TypeError,
            id="masked-array",
        ),
        pytest.param(
            np.array(0.0),
            ValueError,
            id="scalar-array",
        ),
        pytest.param(
            np.empty(0),
            ValueError,
            id="empty-mono",
        ),
        pytest.param(
            np.empty((0, 4)),
            ValueError,
            id="empty-channel-dimension",
        ),
        pytest.param(
            np.empty((2, 0)),
            ValueError,
            id="empty-sample-dimension",
        ),
        pytest.param(
            np.zeros((2, 2, 4)),
            ValueError,
            id="three-dimensional",
        ),
        pytest.param(
            np.array([0.0, np.nan]),
            ValueError,
            id="nan",
        ),
        pytest.param(
            np.array([0.0, np.inf]),
            ValueError,
            id="positive-infinity",
        ),
        pytest.param(
            np.array([0.0, -np.inf]),
            ValueError,
            id="negative-infinity",
        ),
    ],
)
def test_plot_waveform_rejects_invalid_signal(signal, exception):
    existing_figures = plt.get_fignums()

    with pytest.raises(exception):
        plot_waveform(signal, sample_rate=48000)

    assert plt.get_fignums() == existing_figures


@pytest.mark.parametrize(
    "sample_rate, exception",
    [
        (0, ValueError),
        (-48000, ValueError),
        (48000.0, TypeError),
        ("48000", TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
    ],
)
def test_plot_waveform_rejects_invalid_sample_rate(
    sample_rate,
    exception,
):
    signal = np.zeros(4)
    existing_figures = plt.get_fignums()

    with pytest.raises(exception):
        plot_waveform(
            signal,
            sample_rate=sample_rate,
        )

    assert plt.get_fignums() == existing_figures


def test_plot_waveform_rejects_invalid_axes():
    signal = np.zeros(4)

    with pytest.raises(TypeError):
        plot_waveform(
            signal,
            sample_rate=48000,
            ax=object(),
        )


@pytest.mark.parametrize(
    "signal, sample_rate",
    [
        (np.array([np.nan]), 48000),
        (np.zeros(4), 0),
    ],
)
def test_plot_waveform_invalid_input_preserves_axes(
    signal,
    sample_rate,
):
    _, ax = plt.subplots()

    (existing_line,) = ax.plot([0.0, 1.0], [1.0, 0.0])

    ax.set_xlabel("Existing x label")
    ax.set_ylabel("Existing y label")
    ax.set_xlim(-1.0, 2.0)

    with pytest.raises(ValueError):
        plot_waveform(
            signal,
            sample_rate=sample_rate,
            ax=ax,
        )

    assert len(ax.lines) == 1
    assert ax.lines[0] is existing_line
    assert ax.get_xlabel() == "Existing x label"
    assert ax.get_ylabel() == "Existing y label"
    assert ax.get_xlim() == (-1.0, 2.0)


def test_plot_waveform_headless_rendering():
    signal = np.array(
        [
            [0.0, 0.5, -0.5],
            [0.0, 0.25, -0.25],
        ]
    )

    ax = plot_waveform(signal, sample_rate=48000)

    ax.figure.canvas.draw()


def test_plot_amplitude_spectrum_linear():
    signal = np.array([1.0, 0.0, 0.0, 0.0])
    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(spectrum)

    assert len(ax.lines) == 1

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        [0.0, 2.0, 4.0],
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        [0.25, 0.5, 0.25],
    )

    assert ax.get_xlabel() == "Frequency (Hz)"
    assert ax.get_ylabel() == "Peak amplitude (linear)"


def test_plot_amplitude_spectrum_odd_length():
    signal = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    spectrum = compute_spectrum(signal, sample_rate=10)

    ax = plot_amplitude_spectrum(spectrum)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        [0.0, 2.0, 4.0],
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [0.2, 0.4, 0.4],
        rtol=1e-14,
        atol=0.0,
    )


def test_plot_amplitude_spectrum_db():
    signal = np.array([1.0, 0.0, 0.0, 0.0])
    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(spectrum, unit="db")

    expected = 20.0 * np.log10([0.25, 0.5, 0.25])

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        expected,
        rtol=1e-14,
        atol=0.0,
    )

    assert ax.get_ylabel() == "Peak amplitude (dBFS)"


def test_plot_amplitude_spectrum_default_db_floor():
    signal = np.full(4, 1e-8)
    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(spectrum, unit="db")

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        [-120.0, -120.0, -120.0],
    )


def test_plot_amplitude_spectrum_custom_db_floor():
    signal = np.full(4, 1e-8)
    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(
        spectrum,
        unit="db",
        db_floor=-180.0,
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [-160.0, -180.0, -180.0],
        rtol=0.0,
        atol=1e-12,
    )


def test_plot_amplitude_spectrum_multichannel():
    signal = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0, 0.0],
        ]
    )

    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(spectrum)

    assert len(ax.lines) == 2

    expected = [
        [0.25, 0.5, 0.25],
        [0.125, 0.25, 0.125],
    ]

    for index, line in enumerate(ax.lines):
        np.testing.assert_array_equal(
            line.get_xdata(),
            [0.0, 2.0, 4.0],
        )

        np.testing.assert_array_equal(
            line.get_ydata(),
            expected[index],
        )

        assert line.get_label() == f"Channel {index + 1}"

    assert ax.get_legend() is not None


def test_plot_amplitude_spectrum_single_bin():
    spectrum = compute_spectrum(
        np.array([0.5]),
        sample_rate=48000,
    )

    ax = plot_amplitude_spectrum(spectrum)

    line = ax.lines[0]

    np.testing.assert_array_equal(line.get_xdata(), [0.0])
    np.testing.assert_array_equal(line.get_ydata(), [0.5])

    assert line.get_marker() == "o"


def test_plot_amplitude_spectrum_hann():
    signal = np.array([0.0, 0.0, 1.0, 0.0])

    spectrum = compute_spectrum(
        signal,
        sample_rate=8,
        window="hann",
    )

    ax = plot_amplitude_spectrum(spectrum)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        [0.0, 2.0, 4.0],
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [0.5, 1.0, 0.5],
        rtol=1e-14,
        atol=0.0,
    )


def test_plot_amplitude_spectrum_explicit_single_channel():
    signal = np.array([[1.0, 0.0, 0.0, 0.0]])

    spectrum = compute_spectrum(signal, sample_rate=8)
    ax = plot_amplitude_spectrum(spectrum)

    assert len(ax.lines) == 1

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        [0.25, 0.5, 0.25],
    )

    assert ax.get_legend() is None


def test_plot_amplitude_spectrum_above_full_scale():
    signal = np.full(4, 2.0)

    spectrum = compute_spectrum(signal, sample_rate=8)
    ax = plot_amplitude_spectrum(spectrum, unit="db")

    assert ax.lines[0].get_ydata()[0] == pytest.approx(20.0 * np.log10(2.0))


def test_plot_amplitude_spectrum_linear_ignores_db_floor():
    signal = np.full(4, 1e-8)
    spectrum = compute_spectrum(signal, sample_rate=8)

    ax = plot_amplitude_spectrum(
        spectrum,
        unit="linear",
        db_floor=-40.0,
    )

    np.testing.assert_allclose(
        ax.lines[0].get_ydata(),
        [1e-8, 0.0, 0.0],
        rtol=1e-14,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "unit, expected",
    [
        ("linear", 0.0),
        ("db", -120.0),
    ],
)
def test_plot_amplitude_spectrum_silence(unit, expected):
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    ax = plot_amplitude_spectrum(spectrum, unit=unit)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        np.full(3, expected),
    )


def test_plot_amplitude_spectrum_does_not_mutate_spectrum():
    spectrum = compute_spectrum(
        np.full(4, 1e-8),
        sample_rate=8,
    )

    original_coefficients = spectrum.coefficients.copy()
    original_amplitudes = amplitude_spectrum(spectrum)

    plot_amplitude_spectrum(spectrum, unit="db")

    np.testing.assert_array_equal(
        spectrum.coefficients,
        original_coefficients,
    )

    np.testing.assert_array_equal(
        amplitude_spectrum(spectrum),
        original_amplitudes,
    )

    assert not spectrum.coefficients.flags.writeable


def test_plot_amplitude_spectrum_does_not_recompute_fft(
    monkeypatch,
):
    spectrum = compute_spectrum(
        np.array([1.0, 0.0, 0.0, 0.0]),
        sample_rate=8,
    )

    def unexpected_fft(*args, **kwargs):
        pytest.fail("Plotting must not recompute the FFT")

    monkeypatch.setattr(np.fft, "rfft", unexpected_fft)

    plot_amplitude_spectrum(spectrum)


def test_plot_amplitude_spectrum_reuses_axes():
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    _, ax = plt.subplots()
    (existing_line,) = ax.plot([0.0, 1.0], [1.0, 0.0])
    ax.set_xlim(0.0, 2.0)

    result = plot_amplitude_spectrum(spectrum, ax=ax)

    assert result is ax
    assert len(ax.lines) == 2
    assert ax.lines[0] is existing_line
    assert ax.get_xlim() == (0.0, 2.0)


def test_plot_amplitude_spectrum_headless_rendering():
    spectrum = compute_spectrum(
        np.zeros((2, 4)),
        sample_rate=8,
    )

    ax = plot_amplitude_spectrum(spectrum, unit="db")

    ax.figure.canvas.draw()


@pytest.mark.parametrize(
    "spectrum",
    [None, np.zeros(4), object()],
)
def test_plot_amplitude_spectrum_rejects_invalid_spectrum(
    spectrum,
):
    existing_figures = plt.get_fignums()

    with pytest.raises(TypeError):
        plot_amplitude_spectrum(spectrum)

    assert plt.get_fignums() == existing_figures


@pytest.mark.parametrize(
    "unit, exception",
    [
        (None, TypeError),
        (1, TypeError),
        (True, TypeError),
        ("", ValueError),
        ("DB", ValueError),
        ("power", ValueError),
    ],
)
def test_plot_amplitude_spectrum_rejects_invalid_unit(
    unit,
    exception,
):
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    existing_figures = plt.get_fignums()

    with pytest.raises(exception):
        plot_amplitude_spectrum(spectrum, unit=unit)

    assert plt.get_fignums() == existing_figures


@pytest.mark.parametrize(
    "db_floor, exception",
    [
        (None, TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        ("-120", TypeError),
        (1.0 + 0.0j, TypeError),
        (np.array(-120.0), TypeError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        (-np.inf, ValueError),
        (10**400, FloatingPointError),
    ],
)
def test_plot_amplitude_spectrum_rejects_invalid_db_floor(
    db_floor,
    exception,
):
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    existing_figures = plt.get_fignums()

    with pytest.raises(exception):
        plot_amplitude_spectrum(
            spectrum,
            unit="db",
            db_floor=db_floor,
        )

    assert plt.get_fignums() == existing_figures


def test_plot_amplitude_spectrum_validates_unused_db_floor():
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    with pytest.raises(ValueError):
        plot_amplitude_spectrum(
            spectrum,
            unit="linear",
            db_floor=np.nan,
        )


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble does not have a wider range than float64",
)
def test_plot_amplitude_spectrum_db_floor_extended_overflow():
    spectrum = compute_spectrum(
        np.zeros(4),
        sample_rate=8,
    )

    with pytest.raises(FloatingPointError):
        plot_amplitude_spectrum(
            spectrum,
            unit="db",
            db_floor=np.finfo(np.longdouble).max,
        )


def test_plot_amplitude_spectrum_propagates_overflow():
    amplitude = 0.8 * np.finfo(np.float64).max

    signal = np.array(
        [
            0.0,
            -amplitude,
            amplitude,
            amplitude,
        ]
    )

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window="hann",
    )

    existing_figures = plt.get_fignums()

    with pytest.raises(FloatingPointError):
        plot_amplitude_spectrum(spectrum)

    assert plt.get_fignums() == existing_figures


def test_plot_transfer_function_coordinates():
    inputs = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    outputs = inputs * 0.5

    ax = plot_transfer_function(inputs, outputs)

    assert len(ax.lines) == 1

    line = ax.lines[0]

    np.testing.assert_array_equal(
        line.get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        line.get_ydata(),
        outputs,
    )


def test_plot_transfer_function_axis_labels():
    inputs = np.array([-1.0, 1.0])
    outputs = inputs.copy()

    ax = plot_transfer_function(inputs, outputs)

    assert ax.get_xlabel() == "Input amplitude (linear)"
    assert ax.get_ylabel() == "Output amplitude (linear)"
    assert ax.get_legend() is None


def test_plot_transfer_function_nonuniform_coordinates():
    inputs = np.array([-1.0, -0.75, -0.1, 0.9, 1.0])
    outputs = np.tanh(inputs)

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs,
    )


def test_plot_transfer_function_nonmonotonic_output():
    inputs = np.array([-1.0, 0.0, 1.0])
    outputs = np.array([1.0, -1.0, 0.5])

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs,
    )


def test_plot_transfer_function_preserves_amplitudes():
    inputs = np.array([-2.0, 0.0, 2.0])
    outputs = np.array([-4.0, 0.0, 3.0])

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs,
    )


def test_plot_transfer_function_two_points():
    inputs = np.array([-1.0, 1.0])
    outputs = np.array([-0.5, 0.5])

    ax = plot_transfer_function(inputs, outputs)

    assert len(ax.lines) == 1
    assert ax.lines[0].get_xdata().size == 2
    assert ax.lines[0].get_ydata().size == 2


def test_plot_transfer_function_reuses_axes():
    inputs = np.array([-1.0, 0.0, 1.0])
    outputs = np.tanh(inputs)

    _, ax = plt.subplots()

    (existing_line,) = ax.plot(inputs, inputs)
    ax.set_xlim(-2.0, 2.0)
    ax.set_ylim(-2.0, 2.0)

    result = plot_transfer_function(
        inputs,
        outputs,
        ax=ax,
    )

    assert result is ax
    assert len(ax.lines) == 2
    assert ax.lines[0] is existing_line
    assert ax.get_xlim() == (-2.0, 2.0)
    assert ax.get_ylim() == (-2.0, 2.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plot_transfer_function_supported_dtypes(dtype):
    inputs = np.array([-0.9, 0.1, 0.9], dtype=dtype)
    outputs = np.array([-0.7, 0.0, 0.7], dtype=dtype)

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        inputs.astype(np.float64),
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs.astype(np.float64),
    )


def test_plot_transfer_function_read_only_noncontiguous():
    input_base = np.array([-1.0, 9.0, 0.0, 9.0, 1.0, 9.0])
    output_base = np.array([-0.5, 9.0, 0.0, 9.0, 0.5, 9.0])

    inputs = input_base[::2]
    outputs = output_base[::2]

    inputs.setflags(write=False)
    outputs.setflags(write=False)

    assert not inputs.flags.c_contiguous
    assert not outputs.flags.c_contiguous

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_plot_transfer_function_non_native_byte_order(dtype):
    swapped_dtype = np.dtype(dtype).newbyteorder("S")

    inputs = np.array(
        [-1.0, 0.0, 1.0],
        dtype=swapped_dtype,
    )

    outputs = np.array(
        [-0.5, 0.0, 0.5],
        dtype=swapped_dtype,
    )

    ax = plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(
        ax.lines[0].get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        ax.lines[0].get_ydata(),
        outputs,
    )


def test_plot_transfer_function_does_not_mutate_inputs():
    inputs = np.array([-2.0, 0.0, 2.0])
    outputs = np.array([-1.0, 0.0, 1.0])

    original_inputs = inputs.copy()
    original_outputs = outputs.copy()

    plot_transfer_function(inputs, outputs)

    np.testing.assert_array_equal(inputs, original_inputs)
    np.testing.assert_array_equal(outputs, original_outputs)


def test_plot_transfer_function_rejects_mismatched_shapes():
    inputs = np.array([-1.0, 0.0, 1.0])
    outputs = np.array([-0.5, 0.5])

    existing_figures = plt.get_fignums()

    with pytest.raises(ValueError):
        plot_transfer_function(inputs, outputs)

    assert plt.get_fignums() == existing_figures


def test_plot_transfer_function_rejects_single_point():
    inputs = np.array([0.0])
    outputs = np.array([0.0])

    with pytest.raises(ValueError):
        plot_transfer_function(inputs, outputs)


@pytest.mark.parametrize(
    "inputs",
    [
        pytest.param(
            np.array([0.0, 0.0, 1.0]),
            id="duplicate",
        ),
        pytest.param(
            np.array([1.0, 0.0, -1.0]),
            id="descending",
        ),
        pytest.param(
            np.array([-1.0, 1.0, 0.0]),
            id="unordered",
        ),
        pytest.param(
            np.array([-0.0, 0.0]),
            id="signed-zero-duplicate",
        ),
    ],
)
def test_plot_transfer_function_rejects_unordered_inputs(inputs):
    outputs = np.zeros_like(inputs)
    existing_figures = plt.get_fignums()

    with pytest.raises(ValueError):
        plot_transfer_function(inputs, outputs)

    assert plt.get_fignums() == existing_figures


@pytest.mark.parametrize("coordinate", ["input", "output"])
@pytest.mark.parametrize(
    "invalid, exception",
    [
        pytest.param(
            [0.0, 1.0],
            TypeError,
            id="list",
        ),
        pytest.param(
            np.array([0, 1]),
            TypeError,
            id="integer-dtype",
        ),
        pytest.param(
            np.array([0.0, 1.0], dtype=np.float16),
            TypeError,
            id="float16-dtype",
        ),
        pytest.param(
            np.array([0.0j, 1.0j]),
            TypeError,
            id="complex-dtype",
        ),
        pytest.param(
            np.ma.array([0.0, 1.0]),
            TypeError,
            id="masked-array",
        ),
        pytest.param(
            np.array(0.0),
            ValueError,
            id="scalar",
        ),
        pytest.param(
            np.empty(0),
            ValueError,
            id="empty",
        ),
        pytest.param(
            np.array([[0.0, 1.0]]),
            ValueError,
            id="two-dimensional",
        ),
        pytest.param(
            np.array([0.0, np.nan]),
            ValueError,
            id="nan",
        ),
        pytest.param(
            np.array([0.0, np.inf]),
            ValueError,
            id="positive-infinity",
        ),
        pytest.param(
            np.array([-np.inf, 0.0]),
            ValueError,
            id="negative-infinity",
        ),
    ],
)
def test_plot_transfer_function_rejects_invalid_coordinates(
    coordinate,
    invalid,
    exception,
):
    valid = np.array([0.0, 1.0])

    if coordinate == "input":
        inputs, outputs = invalid, valid
    else:
        inputs, outputs = valid, invalid

    existing_figures = plt.get_fignums()

    with pytest.raises(exception):
        plot_transfer_function(inputs, outputs)

    assert plt.get_fignums() == existing_figures


def test_plot_transfer_function_extreme_finite_coordinates():
    largest = np.finfo(np.float64).max

    inputs = np.array([-largest, largest])
    outputs = np.array([-1.0, 1.0])

    _, ax = plt.subplots()

    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)

    with np.errstate(over="raise"):
        result = plot_transfer_function(
            inputs,
            outputs,
            ax=ax,
        )

    np.testing.assert_array_equal(
        result.lines[0].get_xdata(),
        inputs,
    )

    np.testing.assert_array_equal(
        result.lines[0].get_ydata(),
        outputs,
    )


def test_plot_transfer_function_rejects_invalid_axes():
    inputs = np.array([-1.0, 1.0])
    outputs = np.array([-0.5, 0.5])

    with pytest.raises(TypeError):
        plot_transfer_function(
            inputs,
            outputs,
            ax=object(),
        )


def test_plot_transfer_function_invalid_input_preserves_axes():
    inputs = np.array([0.0, 0.0])
    outputs = np.array([0.0, 1.0])

    _, ax = plt.subplots()

    (existing_line,) = ax.plot([-1.0, 1.0], [-1.0, 1.0])

    ax.set_xlabel("Existing x label")
    ax.set_ylabel("Existing y label")

    with pytest.raises(ValueError):
        plot_transfer_function(inputs, outputs, ax=ax)

    assert len(ax.lines) == 1
    assert ax.lines[0] is existing_line
    assert ax.get_xlabel() == "Existing x label"
    assert ax.get_ylabel() == "Existing y label"


def test_plot_transfer_function_headless_rendering():
    inputs = np.linspace(-1.0, 1.0, 101)
    outputs = np.tanh(inputs)

    ax = plot_transfer_function(inputs, outputs)

    ax.figure.canvas.draw()
