from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from dsp_lab.metrics import (
    amplitude_to_db,
    crest_factor,
    dc_offset,
    peak_amplitude,
    rms_amplitude,
    signal_energy,
)
from dsp_lab.signals import impulse, sine
from dsp_lab.spectrum import (
    Spectrum,
    _periodic_hann,
    amplitude_spectrum,
    compute_spectrum,
    frequency_axis,
    harmonic_amplitudes,
)


@pytest.mark.parametrize(
    ("sample_rate", "num_samples", "expected"),
    [
        (48000, 1, [0.0]),
        (48000, 2, [0.0, 24000.0]),
        (12, 3, [0.0, 4.0]),
        (8, 4, [0.0, 2.0, 4.0]),
        (10, 5, [0.0, 2.0, 4.0]),
        (48000, 8, [0.0, 6000.0, 12000.0, 18000.0, 24000.0]),
    ],
)
def test_frequency_axis_known_coordinates(sample_rate, num_samples, expected):
    result = frequency_axis(
        sample_rate=sample_rate,
        num_samples=num_samples,
    )

    assert result.dtype == np.float64
    assert result.shape == (num_samples // 2 + 1,)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
@pytest.mark.parametrize("num_samples", [7, 8, 1023, 1024, 4800, 4801])
def test_frequency_axis_spacing_and_endpoints(sample_rate, num_samples):
    result = frequency_axis(sample_rate=sample_rate, num_samples=num_samples)
    spacing = sample_rate / num_samples

    assert result.shape == (num_samples // 2 + 1,)
    assert result[0] == 0.0
    assert np.all(np.diff(result) > 0.0)

    np.testing.assert_allclose(
        np.diff(result),
        spacing,
        rtol=1e-12,
        atol=0.0,
    )

    if num_samples % 2 == 0:
        assert result[-1] == pytest.approx(sample_rate / 2, rel=1e-12, abs=0.0)
    else:
        assert result[-1] < sample_rate / 2
        assert result[-1] == pytest.approx(
            (num_samples // 2) * spacing,
            rel=1e-12,
            abs=0.0,
        )


def test_frequency_axis_accepts_numpy_integer_scalars():
    result = frequency_axis(
        sample_rate=np.int64(48000),
        num_samples=np.uint64(8),
    )

    np.testing.assert_array_equal(
        result,
        np.array([0.0, 6000.0, 12000.0, 18000.0, 24000.0]),
    )


@pytest.mark.parametrize("parameter", ["sample_rate", "num_samples"])
@pytest.mark.parametrize("value", [0, -1, np.int64(-8)])
def test_frequency_axis_rejects_nonpositive_parameters(parameter, value):
    kwargs = {"sample_rate": 48000, "num_samples": 8}
    kwargs[parameter] = value

    with pytest.raises(ValueError, match=parameter):
        frequency_axis(**kwargs)


@pytest.mark.parametrize("parameter", ["sample_rate", "num_samples"])
@pytest.mark.parametrize(
    "value",
    [None, True, False, np.bool_(True), 8.0, np.float64(8.0), "8", 1j],
)
def test_frequency_axis_rejects_invalid_parameter_types(parameter, value):
    kwargs = {"sample_rate": 48000, "num_samples": 8}
    kwargs[parameter] = value

    with pytest.raises(TypeError, match=parameter):
        frequency_axis(**kwargs)


def test_frequency_axis_rejects_unrepresentable_sample_rate():
    with pytest.raises(FloatingPointError, match="sample_rate"):
        frequency_axis(sample_rate=10**400, num_samples=8)


def test_frequency_axis_handles_large_representable_sample_rate():
    sample_rate = int(np.finfo(np.float64).max)

    with np.errstate(all="raise"):
        result = frequency_axis(sample_rate=sample_rate, num_samples=4)

    expected = np.array([0.0, sample_rate / 4, sample_rate / 2])
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("num_samples", [8, 9])
@pytest.mark.parametrize("channels", [None, 1, 2, 4])
def test_spectrum_preserves_coefficient_shape(num_samples, channels):
    bin_count = num_samples // 2 + 1
    shape = (bin_count,) if channels is None else (channels, bin_count)
    coefficients = np.full(shape, 0.5 + 0.25j, dtype=np.complex128)

    coefficients[..., 0] = 0.5
    if num_samples % 2 == 0:
        coefficients[..., -1] = 0.5

    spectrum = Spectrum(
        coefficients=coefficients,
        sample_rate=48000,
        num_samples=num_samples,
        window="rectangular",
        window_sum=float(num_samples),
    )

    assert spectrum.coefficients.shape == shape
    assert spectrum.coefficients.dtype == np.complex128
    assert spectrum.sample_rate == 48000
    assert spectrum.num_samples == num_samples
    assert spectrum.window == "rectangular"
    assert spectrum.window_sum == float(num_samples)

    np.testing.assert_array_equal(
        spectrum.coefficients,
        coefficients,
    )


@pytest.mark.parametrize(
    ("num_samples", "window", "window_sum", "expected_frequencies", "expected_gain"),
    [
        (1, "rectangular", 1.0, [0.0], 1.0),
        (8, "rectangular", 8.0, [0.0, 9.0, 18.0, 27.0, 36.0], 1.0),
        (9, "rectangular", 9.0, [0.0, 8.0, 16.0, 24.0, 32.0], 1.0),
        (8, "hann", 4.0, [0.0, 9.0, 18.0, 27.0, 36.0], 0.5),
        (9, "hann", 4.5, [0.0, 8.0, 16.0, 24.0, 32.0], 0.5),
    ],
)
def test_spectrum_derived_properties(
    num_samples,
    window,
    window_sum,
    expected_frequencies,
    expected_gain,
):
    spectrum = Spectrum(
        coefficients=np.zeros(
            num_samples // 2 + 1,
            dtype=np.complex128,
        ),
        sample_rate=72,
        num_samples=num_samples,
        window=window,
        window_sum=window_sum,
    )

    assert spectrum.frequencies.dtype == np.float64
    np.testing.assert_array_equal(
        spectrum.frequencies,
        expected_frequencies,
    )

    assert type(spectrum.bin_spacing) is float
    assert spectrum.bin_spacing == 72 / num_samples

    assert type(spectrum.coherent_gain) is float
    assert spectrum.coherent_gain == expected_gain


def test_spectrum_owns_read_only_coefficients():
    coefficients = np.array(
        [1.0, 2.0 + 3.0j, -4.0],
        dtype=np.complex128,
    )
    original = coefficients.copy()

    spectrum = Spectrum(
        coefficients=coefficients,
        sample_rate=8,
        num_samples=4,
        window="rectangular",
        window_sum=4.0,
    )

    assert not spectrum.coefficients.flags.writeable
    assert coefficients.flags.writeable
    assert not np.shares_memory(
        spectrum.coefficients,
        coefficients,
    )

    with pytest.raises(ValueError, match="read-only"):
        spectrum.coefficients[0] = 0.0

    coefficients[:] = 0.0

    np.testing.assert_array_equal(
        spectrum.coefficients,
        original,
    )


@pytest.mark.parametrize(
    "field",
    ["coefficients", "sample_rate", "num_samples", "window", "window_sum"],
)
def test_spectrum_fields_are_frozen(field):
    spectrum = Spectrum(
        coefficients=np.zeros(3, dtype=np.complex128),
        sample_rate=8,
        num_samples=4,
        window="rectangular",
        window_sum=4.0,
    )

    with pytest.raises(FrozenInstanceError):
        setattr(spectrum, field, None)


def test_spectrum_frequency_arrays_are_independent():
    spectrum = Spectrum(
        coefficients=np.zeros(3, dtype=np.complex128),
        sample_rate=8,
        num_samples=4,
        window="rectangular",
        window_sum=4.0,
    )

    frequencies = spectrum.frequencies
    frequencies[:] = -1.0

    np.testing.assert_array_equal(
        spectrum.frequencies,
        [0.0, 2.0, 4.0],
    )


def test_compute_spectrum_known_complex_coefficients():
    signal = np.array([1.0, 2.0, 3.0, 4.0])

    spectrum = compute_spectrum(signal, sample_rate=8)

    np.testing.assert_allclose(
        spectrum.coefficients,
        np.array([10.0, -2.0 + 2.0j, -2.0]),
        rtol=1e-12,
        atol=1e-15,
    )

    np.testing.assert_array_equal(
        spectrum.frequencies,
        [0.0, 2.0, 4.0],
    )


@pytest.mark.parametrize("num_samples", [1, 8, 9])
@pytest.mark.parametrize("amplitude", [0.0, 0.75, -0.5])
def test_compute_spectrum_constant_signal(num_samples, amplitude):
    signal = np.full(num_samples, amplitude, dtype=np.float64)

    expected = np.zeros(num_samples // 2 + 1, dtype=np.complex128)
    expected[0] = num_samples * amplitude

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("num_samples", "sample_index"),
    [(1, 0), (8, 0), (8, 1), (9, 0), (9, 2), (9, 8)],
)
@pytest.mark.parametrize("amplitude", [1.0, -0.5])
def test_compute_spectrum_impulse(num_samples, sample_index, amplitude):
    signal = impulse(
        sample_rate=48000,
        num_samples=num_samples,
        sample_index=sample_index,
        amplitude=amplitude,
    )

    bins = np.arange(num_samples // 2 + 1)
    expected = amplitude * np.exp(-2j * np.pi * bins * sample_index / num_samples)

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("num_samples", "bin_index"),
    [(32, 3), (33, 3), (33, 16)],
)
@pytest.mark.parametrize("phase", [0.0, np.pi / 2, -np.pi / 4])
def test_compute_spectrum_bin_aligned_sine(num_samples, bin_index, phase):
    sample_rate = 48000
    amplitude = 0.75
    frequency = bin_index * sample_rate / num_samples

    signal = sine(
        frequency=frequency,
        sample_rate=sample_rate,
        num_samples=num_samples,
        amplitude=amplitude,
        phase=phase,
    )

    expected = np.zeros(num_samples // 2 + 1, dtype=np.complex128)
    expected[bin_index] = -1j * num_samples * amplitude / 2 * np.exp(1j * phase)

    spectrum = compute_spectrum(signal, sample_rate=sample_rate)

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-11,
    )


def test_compute_spectrum_nyquist_sequence():
    signal = np.array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5])

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        spectrum.coefficients,
        np.array([0.0, 0.0, 0.0, 0.0, 4.0]),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("window", "num_samples"),
    [
        ("rectangular", 1),
        ("rectangular", 8),
        ("rectangular", 9),
        ("hann", 2),
        ("hann", 8),
        ("hann", 9),
    ],
)
@pytest.mark.parametrize("channels", [None, 1, 2, 4])
def test_compute_spectrum_result_contract(dtype, window, num_samples, channels):
    signal_shape = (num_samples,) if channels is None else (channels, num_samples)
    signal = np.ones(signal_shape, dtype=dtype)
    original = signal.copy()

    spectrum = compute_spectrum(
        signal,
        sample_rate=np.int64(48000),
        window=window,
    )

    bin_count = num_samples // 2 + 1
    expected_shape = (bin_count,) if channels is None else (channels, bin_count)
    expected_gain = 1.0 if window == "rectangular" else 0.5

    assert isinstance(spectrum, Spectrum)
    assert spectrum.coefficients.shape == expected_shape
    assert spectrum.coefficients.dtype == np.complex128
    assert not spectrum.coefficients.flags.writeable
    assert spectrum.sample_rate == 48000
    assert type(spectrum.sample_rate) is int
    assert spectrum.num_samples == num_samples
    assert spectrum.window == window
    assert type(spectrum.window_sum) is float
    assert spectrum.window_sum == pytest.approx(num_samples * expected_gain)
    assert spectrum.coherent_gain == pytest.approx(expected_gain)

    np.testing.assert_array_equal(signal, original)
    assert signal.dtype == dtype


def test_compute_spectrum_measures_channels_independently():
    signal = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )

    expected = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1j, -1.0],
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


def test_compute_spectrum_is_snapshot_of_signal():
    signal = np.array([1.0, 0.0, 0.0, 0.0])
    spectrum = compute_spectrum(signal, sample_rate=48000)

    signal[:] = 0.0

    np.testing.assert_array_equal(
        spectrum.coefficients,
        np.ones(3, dtype=np.complex128),
    )


@pytest.mark.parametrize("window", ["rectangular", "hann"])
def test_compute_spectrum_accepts_read_only_noncontiguous_signal(window):
    signal = np.arange(32, dtype=np.float64).reshape(2, 16)[:, ::2]
    expected = compute_spectrum(
        signal.copy(),
        sample_rate=48000,
        window=window,
    )

    assert not signal.flags.c_contiguous
    signal.setflags(write=False)

    result = compute_spectrum(
        signal,
        sample_rate=48000,
        window=window,
    )

    np.testing.assert_array_equal(
        result.coefficients,
        expected.coefficients,
    )


@pytest.mark.parametrize(
    ("signal", "exception", "message"),
    [
        ([1.0], TypeError, "NumPy array"),
        (np.array([1, 2]), TypeError, "dtype"),
        (np.ma.array([1.0], mask=[True]), TypeError, "masked"),
        (np.ones((1, 1, 1)), ValueError, "dimensions"),
        (np.empty((2, 0)), ValueError, "empty"),
        (np.array([1.0, np.nan]), ValueError, "finite"),
        (np.array([[1.0], [np.inf]]), ValueError, "finite"),
    ],
)
def test_compute_spectrum_rejects_invalid_signal(signal, exception, message):
    with pytest.raises(exception, match=message):
        compute_spectrum(signal, sample_rate=48000)


@pytest.mark.parametrize(
    ("sample_rate", "exception"),
    [
        (0, ValueError),
        (48000.0, TypeError),
        (True, TypeError),
        (10**400, FloatingPointError),
    ],
)
def test_compute_spectrum_rejects_invalid_sample_rate(sample_rate, exception):
    with pytest.raises(exception, match="sample_rate"):
        compute_spectrum(np.ones(8), sample_rate=sample_rate)


@pytest.mark.parametrize("amplitude", [1e-300, 1e300])
def test_compute_spectrum_handles_representable_extreme_amplitudes(amplitude):
    signal = np.array([amplitude, 0.0, 0.0, 0.0])

    with np.errstate(all="raise"):
        spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        spectrum.coefficients,
        np.full(3, amplitude, dtype=np.complex128),
    )


def test_compute_spectrum_rejects_overflowing_coefficients():
    signal = np.full((2, 8), 0.5)
    signal[1, :] = np.finfo(np.float64).max

    with np.errstate(all="raise"):
        with pytest.raises(FloatingPointError, match="FFT"):
            compute_spectrum(signal, sample_rate=48000)


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([0.0], [0.0]),
        ([-0.75], [0.75]),
        ([0.5, -0.5], [0.0, 0.5]),
        ([0.25] * 4, [0.25, 0.0, 0.0]),
        ([-0.5] * 5, [0.5, 0.0, 0.0]),
        ([1.0, 2.0, 3.0, 4.0], [2.5, np.sqrt(2.0), 0.5]),
        ([1.0, 0.0, 0.0, 0.0], [0.25, 0.5, 0.25]),
        ([1.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0]),
        ([0.0] * 4, [0.0, 0.0, 0.0]),
    ],
)
def test_amplitude_spectrum_known_values(samples, expected):
    spectrum = compute_spectrum(
        np.array(samples, dtype=np.float64),
        sample_rate=48000,
    )

    np.testing.assert_allclose(
        amplitude_spectrum(spectrum),
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("num_samples", [1, 2, 3, 8, 9])
@pytest.mark.parametrize("amplitude", [1.0, -0.5])
def test_amplitude_spectrum_shifted_impulse(num_samples, amplitude):
    signal = impulse(
        sample_rate=48000,
        num_samples=num_samples,
        sample_index=num_samples - 1,
        amplitude=amplitude,
    )

    expected = np.full(num_samples // 2 + 1, 2.0 * abs(amplitude) / num_samples)
    expected[0] = abs(amplitude) / num_samples

    if num_samples % 2 == 0:
        expected[-1] = abs(amplitude) / num_samples

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_allclose(
        amplitude_spectrum(spectrum),
        expected,
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    ("num_samples", "bin_index"),
    [(32, 3), (33, 16), (4800, 100)],
)
@pytest.mark.parametrize("amplitude", [0.125, 0.5, 2.0])
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_amplitude_spectrum_bin_aligned_sine(num_samples, bin_index, amplitude, phase):
    sample_rate = 48000

    signal = sine(
        frequency=bin_index * sample_rate / num_samples,
        sample_rate=sample_rate,
        num_samples=num_samples,
        amplitude=amplitude,
        phase=phase,
    )

    expected = np.zeros(num_samples // 2 + 1, dtype=np.float64)
    expected[bin_index] = amplitude

    spectrum = compute_spectrum(signal, sample_rate=sample_rate)

    np.testing.assert_allclose(
        amplitude_spectrum(spectrum),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("num_samples", [1, 8, 9])
@pytest.mark.parametrize("channels", [None, 1, 2, 4])
def test_amplitude_spectrum_result_contract(dtype, num_samples, channels):
    shape = (num_samples,) if channels is None else (channels, num_samples)
    spectrum = compute_spectrum(np.ones(shape, dtype=dtype), sample_rate=48000)

    amplitudes = amplitude_spectrum(spectrum)

    assert isinstance(amplitudes, np.ndarray)
    assert amplitudes.dtype == np.float64
    assert amplitudes.shape == spectrum.coefficients.shape
    assert np.all(np.isfinite(amplitudes))
    assert np.all(amplitudes >= 0.0)


def test_amplitude_spectrum_measures_channels_independently():
    signal = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.5, 0.0, 0.0],
            [-0.5, -0.5, -0.5, -0.5],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    expected = np.array(
        [
            [0.25, 0.5, 0.25],
            [0.125, 0.25, 0.125],
            [0.5, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    spectrum = compute_spectrum(signal, sample_rate=48000)

    np.testing.assert_array_equal(
        amplitude_spectrum(spectrum),
        expected,
    )


def test_amplitude_spectrum_preserves_complex_coefficients():
    spectrum = compute_spectrum(
        np.array([1.0, 2.0, 3.0, 4.0]),
        sample_rate=48000,
    )
    original = spectrum.coefficients.copy()

    amplitudes = amplitude_spectrum(spectrum)
    expected = amplitudes.copy()

    assert not np.shares_memory(amplitudes, spectrum.coefficients)
    amplitudes[:] = 0.0

    np.testing.assert_array_equal(spectrum.coefficients, original)
    np.testing.assert_array_equal(amplitude_spectrum(spectrum), expected)


@pytest.mark.parametrize("value", [None, np.ones(3), 1.0, "spectrum"])
def test_amplitude_spectrum_rejects_invalid_input_types(value):
    with pytest.raises(TypeError, match="Spectrum"):
        amplitude_spectrum(value)


def test_amplitude_spectrum_supports_decibel_conversion():
    spectrum = compute_spectrum(np.full(8, 0.5), sample_rate=48000)
    amplitudes = amplitude_spectrum(spectrum)

    with np.errstate(all="raise"):
        levels = amplitude_to_db(amplitudes)

    assert levels[0] == pytest.approx(-6.020599913279624)
    assert np.all(np.isneginf(levels[1:]))


def test_amplitude_spectrum_avoids_intermediate_magnitude_overflow():
    amplitude = 0.4 * np.finfo(np.float64).max
    signal = np.array([amplitude, -amplitude, -amplitude, amplitude])

    spectrum = compute_spectrum(signal, sample_rate=48000)

    with np.errstate(over="ignore"):
        assert np.isinf(np.abs(spectrum.coefficients[1]))

    with np.errstate(all="raise"):
        result = amplitude_spectrum(spectrum)

    expected = np.array([0.0, np.sqrt(2.0) * amplitude, 0.0])

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=0.0,
    )


def test_amplitude_spectrum_preserves_representable_subnormal_bin():
    smallest = np.finfo(np.float64).smallest_subnormal
    signal = np.array([smallest, 0.0, 0.0])
    spectrum = compute_spectrum(signal, sample_rate=48000)

    with np.errstate(all="raise"):
        result = amplitude_spectrum(spectrum)

    np.testing.assert_array_equal(result, [0.0, smallest])


@pytest.mark.parametrize(
    ("num_samples", "expected"),
    [
        (2, [0.0, 1.0]),
        (3, [0.0, 0.75, 0.75]),
        (4, [0.0, 0.5, 1.0, 0.5]),
        (
            5,
            [
                0.0,
                (5.0 - np.sqrt(5.0)) / 8.0,
                (5.0 + np.sqrt(5.0)) / 8.0,
                (5.0 + np.sqrt(5.0)) / 8.0,
                (5.0 - np.sqrt(5.0)) / 8.0,
            ],
        ),
    ],
)
def test_periodic_hann_known_values(num_samples, expected):
    window = _periodic_hann(num_samples)

    assert window.shape == (num_samples,)
    assert window.dtype == np.float64

    np.testing.assert_allclose(
        window,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("num_samples", [2, 3, 8, 9, 1024, 1025])
def test_periodic_hann_coherent_gain(num_samples):
    window = _periodic_hann(num_samples)

    assert np.all((window >= 0.0) & (window <= 1.0))
    assert window[0] == 0.0
    assert window[-1] > 0.0

    assert np.sum(window) == pytest.approx(
        num_samples / 2.0,
        rel=1e-12,
    )


def test_compute_spectrum_default_window_is_rectangular():
    signal = np.array([1.0, 2.0, 3.0, 4.0])

    default = compute_spectrum(signal, sample_rate=48000)
    explicit = compute_spectrum(
        signal,
        sample_rate=48000,
        window="rectangular",
    )

    np.testing.assert_array_equal(
        default.coefficients,
        explicit.coefficients,
    )

    assert default.window == explicit.window == "rectangular"
    assert default.window_sum == explicit.window_sum == 4.0


@pytest.mark.parametrize("num_samples", [2, 3, 4, 5, 8, 9])
@pytest.mark.parametrize("amplitude", [0.5, -0.5])
def test_compute_spectrum_hann_constant_signal(num_samples, amplitude):
    signal = np.full(num_samples, amplitude)

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window="hann",
    )

    expected = np.zeros(
        num_samples // 2 + 1,
        dtype=np.complex128,
    )

    expected[0] = amplitude * num_samples / 2.0

    if num_samples == 2:
        expected[1] = -amplitude
    else:
        expected[1] = -amplitude * num_samples / 4.0

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_compute_spectrum_hann_measures_channels_independently():
    signal = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    expected = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, -0.5j, -0.5],
            [1.0, -1.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.complex128,
    )

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window="hann",
    )

    np.testing.assert_allclose(
        spectrum.coefficients,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("window", [None, 1, True, np.array(["hann"])])
def test_compute_spectrum_rejects_nonstring_window(window):
    with pytest.raises(TypeError, match="window"):
        compute_spectrum(
            np.ones(8),
            sample_rate=48000,
            window=window,
        )


@pytest.mark.parametrize("window", ["", "Hann", "hanning", "blackman"])
def test_compute_spectrum_rejects_unsupported_window(window):
    with pytest.raises(ValueError, match="window"):
        compute_spectrum(
            np.ones(8),
            sample_rate=48000,
            window=window,
        )


def test_compute_spectrum_rejects_single_sample_hann():
    with pytest.raises(ValueError, match="at least two samples"):
        compute_spectrum(
            np.ones(1),
            sample_rate=48000,
            window="hann",
        )


@pytest.mark.parametrize(
    ("num_samples", "bin_index"),
    [(32, 3), (33, 3), (4800, 100)],
)
@pytest.mark.parametrize("amplitude", [0.125, 0.5, 2.0])
@pytest.mark.parametrize("phase", [0.0, np.pi / 2])
def test_amplitude_spectrum_hann_bin_aligned_sine(num_samples, bin_index, amplitude, phase):
    sample_rate = 48000

    signal = sine(
        frequency=bin_index * sample_rate / num_samples,
        sample_rate=sample_rate,
        num_samples=num_samples,
        amplitude=amplitude,
        phase=phase,
    )

    spectrum = compute_spectrum(
        signal,
        sample_rate=sample_rate,
        window="hann",
    )

    expected = np.zeros(
        num_samples // 2 + 1,
        dtype=np.float64,
    )

    expected[bin_index - 1] = amplitude / 2.0
    expected[bin_index] = amplitude
    expected[bin_index + 1] = amplitude / 2.0

    np.testing.assert_allclose(
        amplitude_spectrum(spectrum),
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_amplitude_spectrum_hann_nyquist_sequence():
    signal = np.array([0.5, -0.5] * 4)

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window="hann",
    )

    np.testing.assert_allclose(
        amplitude_spectrum(spectrum),
        [0.0, 0.0, 0.0, 0.5, 0.5],
        rtol=1e-12,
        atol=1e-15,
    )


def test_hann_reduces_distant_leakage_for_off_bin_sine():
    sample_rate = 48000
    num_samples = 128

    signal = sine(
        frequency=5.5 * sample_rate / num_samples,
        sample_rate=sample_rate,
        num_samples=num_samples,
    )

    rectangular = amplitude_spectrum(
        compute_spectrum(
            signal,
            sample_rate=sample_rate,
            window="rectangular",
        )
    )

    hann = amplitude_spectrum(
        compute_spectrum(
            signal,
            sample_rate=sample_rate,
            window="hann",
        )
    )

    assert np.max(hann[20:]) < np.max(rectangular[20:])


def test_amplitude_spectrum_rejects_final_overflow():
    amplitude = 0.8 * np.finfo(np.float64).max
    signal = np.array([0.0, -amplitude, amplitude, amplitude])

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window="hann",
    )

    with pytest.raises(FloatingPointError):
        amplitude_spectrum(spectrum)


def test_harmonic_amplitudes_known_components():
    sample_rate = 48000
    num_samples = 4800
    fundamental = 1000.0

    expected = np.array([0.5, 0.125, 0.0, 0.25, 0.0625])
    signal = np.zeros(num_samples, dtype=np.float64)

    for order, amplitude in enumerate(expected, start=1):
        signal += sine(
            frequency=order * fundamental,
            sample_rate=sample_rate,
            num_samples=num_samples,
            amplitude=amplitude,
            phase=0.17 * order,
        )

    spectrum = compute_spectrum(signal, sample_rate=sample_rate)

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=np.float64(fundamental),
        max_harmonic=np.int64(expected.size),
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_harmonic_amplitudes_measure_channels_independently():
    sample_rate = 48000
    num_samples = 4800
    fundamental = 1000.0

    first = sine(fundamental, sample_rate=sample_rate, num_samples=num_samples)
    second = sine(2 * fundamental, sample_rate=sample_rate, num_samples=num_samples)
    third = sine(3 * fundamental, sample_rate=sample_rate, num_samples=num_samples)

    signal = np.stack(
        [
            0.5 * first + 0.25 * third,
            0.125 * second,
            np.zeros(num_samples),
        ]
    )

    expected = np.array(
        [
            [0.5, 0.0, 0.25],
            [0.0, 0.125, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )

    spectrum = compute_spectrum(signal, sample_rate=sample_rate)

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=fundamental,
        max_harmonic=3,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 1, 2, 4])
@pytest.mark.parametrize("max_harmonic", [1, 3])
def test_harmonic_amplitudes_result_contract(dtype, channels, max_harmonic):
    shape = (32,) if channels is None else (channels, 32)

    spectrum = compute_spectrum(
        np.ones(shape, dtype=dtype),
        sample_rate=48000,
    )

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=3000.0,
        max_harmonic=max_harmonic,
    )

    expected_shape = (max_harmonic,) if channels is None else (channels, max_harmonic)

    assert isinstance(result, np.ndarray)
    assert result.shape == expected_shape
    assert result.dtype == np.float64

    np.testing.assert_array_equal(
        result,
        np.zeros(expected_shape),
    )


@pytest.mark.parametrize(
    ("num_samples", "fundamental_bin", "max_harmonic"),
    [(8, 1, 3), (9, 1, 4), (9, 4, 1), (8, 3, 1)],
)
def test_harmonic_amplitudes_accepts_highest_valid_bins(
    num_samples,
    fundamental_bin,
    max_harmonic,
):
    sample_rate = 48000

    signal = impulse(
        sample_rate=sample_rate,
        num_samples=num_samples,
    )

    spectrum = compute_spectrum(signal, sample_rate=sample_rate)

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=fundamental_bin * sample_rate / num_samples,
        max_harmonic=max_harmonic,
    )

    np.testing.assert_allclose(
        result,
        np.full(max_harmonic, 2.0 / num_samples),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "frequency",
    [np.nextafter(1000.0, 0.0), 1000.0, np.nextafter(1000.0, np.inf)],
)
def test_harmonic_amplitudes_accepts_bin_roundoff(frequency):
    signal = sine(
        1000.0,
        sample_rate=48000,
        num_samples=4800,
        amplitude=0.5,
    )

    spectrum = compute_spectrum(signal, sample_rate=48000)

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=frequency,
        max_harmonic=1,
    )

    np.testing.assert_allclose(result, [0.5], rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("frequency", [1005.0, 1000.000001, 1e-20])
def test_harmonic_amplitudes_rejects_off_bin_fundamental(frequency):
    spectrum = compute_spectrum(
        np.ones(4800),
        sample_rate=48000,
    )

    with pytest.raises(ValueError, match="align"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=frequency,
            max_harmonic=1,
        )


@pytest.mark.parametrize(
    ("num_samples", "fundamental_bin", "max_harmonic"),
    [(8, 1, 4), (9, 1, 5), (8, 2, 2), (9, 2, 3), (8, 1, 10**400)],
)
def test_harmonic_amplitudes_rejects_out_of_band_requests(
    num_samples,
    fundamental_bin,
    max_harmonic,
):
    sample_rate = 48000

    spectrum = compute_spectrum(
        np.ones(num_samples),
        sample_rate=sample_rate,
    )

    with pytest.raises(ValueError, match="Nyquist"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=fundamental_bin * sample_rate / num_samples,
            max_harmonic=max_harmonic,
        )


@pytest.mark.parametrize(
    "frequency",
    [0.0, -1000.0, np.nan, np.inf, -np.inf, 24000.0, 25000.0],
)
def test_harmonic_amplitudes_rejects_invalid_fundamental_values(frequency):
    spectrum = compute_spectrum(np.ones(4800), sample_rate=48000)

    with pytest.raises(ValueError, match="fundamental_frequency"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=frequency,
            max_harmonic=1,
        )


@pytest.mark.parametrize(
    "frequency",
    [None, True, np.bool_(False), "1000", 1j, np.array(1000)],
)
def test_harmonic_amplitudes_rejects_invalid_fundamental_types(frequency):
    spectrum = compute_spectrum(np.ones(4800), sample_rate=48000)

    with pytest.raises(TypeError, match="fundamental_frequency"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=frequency,
            max_harmonic=1,
        )


def test_harmonic_amplitudes_rejects_unrepresentable_fundamental():
    spectrum = compute_spectrum(np.ones(8), sample_rate=48000)

    with pytest.raises(FloatingPointError, match="fundamental_frequency"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=10**400,
            max_harmonic=1,
        )


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble does not have a wider range than float64",
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_harmonic_amplitudes_rejects_extended_precision_overflow(sign):
    spectrum = compute_spectrum(np.ones(8), sample_rate=48000)
    frequency = sign * np.finfo(np.longdouble).max

    with pytest.raises(FloatingPointError, match="fundamental_frequency"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=frequency,
            max_harmonic=1,
        )


@pytest.mark.parametrize("max_harmonic", [0, -1, np.int64(-3)])
def test_harmonic_amplitudes_rejects_nonpositive_harmonic_count(max_harmonic):
    spectrum = compute_spectrum(np.ones(4800), sample_rate=48000)

    with pytest.raises(ValueError, match="max_harmonic"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=1000.0,
            max_harmonic=max_harmonic,
        )


@pytest.mark.parametrize(
    "max_harmonic",
    [None, True, np.bool_(True), 1.0, "3", np.array(3)],
)
def test_harmonic_amplitudes_rejects_invalid_harmonic_count_types(max_harmonic):
    spectrum = compute_spectrum(np.ones(4800), sample_rate=48000)

    with pytest.raises(TypeError, match="max_harmonic"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=1000.0,
            max_harmonic=max_harmonic,
        )


@pytest.mark.parametrize("value", [None, np.ones(3), "spectrum"])
def test_harmonic_amplitudes_rejects_invalid_spectrum_type(value):
    with pytest.raises(TypeError, match="Spectrum"):
        harmonic_amplitudes(
            value,
            fundamental_frequency=1000.0,
            max_harmonic=3,
        )


def test_harmonic_amplitudes_rejects_hann_window():
    spectrum = compute_spectrum(
        np.ones(4800),
        sample_rate=48000,
        window="hann",
    )

    with pytest.raises(ValueError, match="rectangular"):
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=1000.0,
            max_harmonic=3,
        )


def test_harmonic_amplitudes_does_not_mutate_spectrum():
    spectrum = compute_spectrum(
        np.array([1.0] + [0.0] * 7),
        sample_rate=48000,
    )

    original = spectrum.coefficients.copy()

    result = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=6000.0,
        max_harmonic=3,
    )

    result[:] = 0.0

    np.testing.assert_array_equal(
        spectrum.coefficients,
        original,
    )

    np.testing.assert_array_equal(
        harmonic_amplitudes(
            spectrum,
            fundamental_frequency=6000.0,
            max_harmonic=3,
        ),
        [0.25, 0.25, 0.25],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize(
    ("window", "num_samples"),
    [
        ("rectangular", 1),
        ("rectangular", 2),
        ("rectangular", 8),
        ("rectangular", 9),
        ("hann", 2),
        ("hann", 8),
        ("hann", 9),
    ],
)
def test_spectral_and_time_domain_energy_agree(dtype, channels, window, num_samples):
    signal = np.array(
        [0.5, -0.25, 0.125, 1.0, -0.75, 0.25, 0.0, -0.5, 0.625],
        dtype=dtype,
    )[:num_samples]

    if channels is not None:
        signal = np.stack([signal, -0.5 * signal[::-1], np.zeros_like(signal)])[:channels]

    spectrum = compute_spectrum(
        signal,
        sample_rate=48000,
        window=window,
    )

    weights = np.full(spectrum.coefficients.shape[-1], 2.0)
    weights[0] = 1.0

    if num_samples % 2 == 0:
        weights[-1] = 1.0

    spectral_energy = (
        np.sum(
            weights * np.abs(spectrum.coefficients) ** 2,
            axis=-1,
        )
        / num_samples
    )

    reference = signal.astype(np.float64)

    if window == "hann":
        n = np.arange(num_samples, dtype=np.float64)
        reference = reference * np.sin(np.pi * n / num_samples) ** 2

    np.testing.assert_allclose(
        spectral_energy,
        signal_energy(reference),
        rtol=1e-12,
        atol=1e-15,
    )

    np.testing.assert_allclose(
        spectrum.coefficients[..., 0].real / num_samples,
        dc_offset(reference),
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("drive", [0.5, 1.0, 2.0, 4.0])
def test_spectral_measurements_describe_peak_matched_saturation(drive):
    sample_rate = 48000
    fundamental = 1000.0
    amplitude = 0.5
    num_samples = 4800

    original = sine(
        frequency=fundamental,
        sample_rate=sample_rate,
        num_samples=num_samples,
        amplitude=amplitude,
    )

    peak = peak_amplitude(original)
    processed = peak * np.tanh(drive * original / peak) / np.tanh(drive)

    original_spectrum = compute_spectrum(
        original,
        sample_rate=sample_rate,
    )

    processed_spectrum = compute_spectrum(
        processed,
        sample_rate=sample_rate,
    )

    original_harmonics = harmonic_amplitudes(
        original_spectrum,
        fundamental_frequency=fundamental,
        max_harmonic=9,
    )

    processed_harmonics = harmonic_amplitudes(
        processed_spectrum,
        fundamental_frequency=fundamental,
        max_harmonic=9,
    )

    expected_original = np.zeros(9)
    expected_original[0] = amplitude

    np.testing.assert_allclose(
        original_harmonics,
        expected_original,
        rtol=1e-12,
        atol=1e-12,
    )

    assert peak_amplitude(processed) == pytest.approx(peak, rel=1e-12)
    assert rms_amplitude(processed) > rms_amplitude(original)
    assert crest_factor(processed, unit="db") < crest_factor(original, unit="db")

    assert processed_harmonics[2] > 1e-3

    np.testing.assert_allclose(
        processed_harmonics[1::2],
        0.0,
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("quadratic_gain", [-0.5, 0.5, 1.0])
def test_quadratic_transform_produces_expected_dc_and_second_harmonic(quadratic_gain):
    sample_rate = 48000
    fundamental = 1000.0
    amplitude = 0.5
    num_samples = 4800

    original = sine(
        frequency=fundamental,
        sample_rate=sample_rate,
        num_samples=num_samples,
        amplitude=amplitude,
    )

    processed = original + quadratic_gain * original**2
    expected_dc = quadratic_gain * amplitude**2 / 2.0

    spectrum = compute_spectrum(
        processed,
        sample_rate=sample_rate,
    )

    harmonics = harmonic_amplitudes(
        spectrum,
        fundamental_frequency=fundamental,
        max_harmonic=5,
    )

    assert dc_offset(processed) == pytest.approx(
        expected_dc,
        rel=1e-12,
        abs=1e-12,
    )

    assert amplitude_spectrum(spectrum)[0] == pytest.approx(
        abs(expected_dc),
        rel=1e-12,
        abs=1e-12,
    )

    np.testing.assert_allclose(
        harmonics,
        [amplitude, abs(expected_dc), 0.0, 0.0, 0.0],
        rtol=1e-12,
        atol=1e-12,
    )
