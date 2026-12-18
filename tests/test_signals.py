import numpy as np
import pytest

from dsp_lab.signals import (
    _resolve_num_samples,
    impulse,
    silence,
    sine,
    time_axis,
)


@pytest.mark.parametrize(
    ("sample_rate", "duration", "expected"),
    [
        (48000, 1.0, 48000),
        (44100, 1.0, 44100),
        (96000, 0.5, 48000),
        (48000, 0.1, 4800),
        (48000, 0.12345, 5926),
    ],
)
def test_resolve_num_samples_from_duration(
    sample_rate,
    duration,
    expected,
):
    result = _resolve_num_samples(
        sample_rate=sample_rate,
        duration=duration,
    )

    assert result == expected
    assert type(result) is int


@pytest.mark.parametrize("num_samples", [1, 4096, 48000, np.int64(1024)])
def test_resolve_explicit_num_samples(num_samples):
    result = _resolve_num_samples(
        sample_rate=48000,
        num_samples=num_samples,
    )

    assert result == num_samples
    assert type(result) is int


@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (0.3125, 2),
        (0.4375, 4),
    ],
)
def test_resolve_num_samples_uses_ties_to_even(duration, expected):
    result = _resolve_num_samples(
        sample_rate=8,
        duration=duration,
    )

    assert result == expected


def test_resolve_num_samples_accepts_numpy_scalars():
    result = _resolve_num_samples(
        sample_rate=np.int64(48000),
        duration=np.float64(0.5),
    )

    assert result == 24000
    assert type(result) is int


def test_resolve_num_samples_rejects_missing_length():
    with pytest.raises(ValueError, match="exactly one"):
        _resolve_num_samples(sample_rate=48000)


def test_resolve_num_samples_rejects_conflicting_lengths():
    with pytest.raises(ValueError, match="exactly one"):
        _resolve_num_samples(
            sample_rate=48000,
            duration=1.0,
            num_samples=48000,
        )


@pytest.mark.parametrize("sample_rate", [0, -1, -48000])
def test_resolve_num_samples_rejects_nonpositive_sample_rate(sample_rate):
    with pytest.raises(ValueError, match="sample_rate"):
        _resolve_num_samples(
            sample_rate=sample_rate,
            duration=1.0,
        )


@pytest.mark.parametrize(
    "sample_rate",
    [48000.0, "48000", True, False, np.bool_(True)],
)
def test_resolve_num_samples_rejects_invalid_sample_rate_type(sample_rate):
    with pytest.raises(TypeError, match="sample_rate"):
        _resolve_num_samples(
            sample_rate=sample_rate,
            duration=1.0,
        )


@pytest.mark.parametrize("num_samples", [0, -1, -4096])
def test_resolve_num_samples_rejects_nonpositive_count(num_samples):
    with pytest.raises(ValueError, match="num_samples"):
        _resolve_num_samples(
            sample_rate=48000,
            num_samples=num_samples,
        )


@pytest.mark.parametrize(
    "num_samples",
    [1.5, 4096.0, "4096", True, False, np.bool_(True)],
)
def test_resolve_num_samples_rejects_invalid_count_type(num_samples):
    with pytest.raises(TypeError, match="num_samples"):
        _resolve_num_samples(
            sample_rate=48000,
            num_samples=num_samples,
        )


@pytest.mark.parametrize(
    "duration",
    [0.0, -1.0, float("nan"), float("inf"), float("-inf")],
)
def test_resolve_num_samples_rejects_invalid_duration(duration):
    with pytest.raises(ValueError, match="duration"):
        _resolve_num_samples(
            sample_rate=48000,
            duration=duration,
        )


@pytest.mark.parametrize(
    "duration",
    ["1.0", True, False, np.bool_(True), 1j],
)
def test_resolve_num_samples_rejects_invalid_duration_type(duration):
    with pytest.raises(TypeError, match="duration"):
        _resolve_num_samples(
            sample_rate=48000,
            duration=duration,
        )


def test_resolve_num_samples_rejects_duration_rounding_to_zero():
    with pytest.raises(ValueError, match="at least one sample"):
        _resolve_num_samples(
            sample_rate=48000,
            duration=0.000001,
        )


def test_resolve_num_samples_rejects_nonfinite_product():
    with pytest.raises(ValueError, match="nonfinite"):
        _resolve_num_samples(
            sample_rate=48000,
            duration=1e308,
        )


def test_resolve_num_samples_rejects_half_sample_duration():
    with pytest.raises(ValueError, match="at least one sample"):
        _resolve_num_samples(
            sample_rate=8,
            duration=0.0625,
        )


def test_time_axis_matches_known_coordinates():
    result = time_axis(
        sample_rate=4,
        duration=1.0,
    )

    expected = np.array([0.0, 0.25, 0.5, 0.75])

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("sample_rate", "duration", "expected_count"),
    [
        (44100, 1.0, 44100),
        (48000, 1.0, 48000),
        (96000, 0.5, 48000),
        (48000, 0.12345, 5926),
    ],
)
def test_time_axis_shape_and_dtype(
    sample_rate,
    duration,
    expected_count,
):
    result = time_axis(
        sample_rate=sample_rate,
        duration=duration,
    )

    assert result.shape == (expected_count,)
    assert result.dtype == np.float64


def test_time_axis_accepts_explicit_sample_count():
    result = time_axis(
        sample_rate=48000,
        num_samples=4096,
    )

    assert result.shape == (4096,)


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_time_axis_first_and_last_sample(sample_rate):
    num_samples = 4096

    result = time_axis(
        sample_rate=sample_rate,
        num_samples=num_samples,
    )

    assert result[0] == 0.0
    assert result[-1] == pytest.approx(
        (num_samples - 1) / sample_rate,
        rel=0.0,
        abs=1e-15,
    )


@pytest.mark.parametrize("sample_rate", [44100, 48000, 96000])
def test_time_axis_has_correct_sample_spacing(sample_rate):
    result = time_axis(
        sample_rate=sample_rate,
        duration=1.0,
    )

    intervals = np.diff(result)

    np.testing.assert_allclose(
        intervals,
        1.0 / sample_rate,
        rtol=0.0,
        atol=1e-15,
    )


def test_time_axis_preserves_sample_rate_after_rounding():
    result = time_axis(
        sample_rate=48000,
        duration=0.12345,
    )

    assert result.size == 5926

    np.testing.assert_allclose(
        np.diff(result),
        1.0 / 48000,
        rtol=0.0,
        atol=1e-15,
    )


def test_time_axis_single_sample():
    result = time_axis(
        sample_rate=48000,
        num_samples=1,
    )

    np.testing.assert_array_equal(
        result,
        np.array([0.0]),
    )


def test_time_axis_accepts_numpy_scalars():
    result = time_axis(
        sample_rate=np.int64(8),
        duration=np.float64(0.5),
    )

    np.testing.assert_array_equal(
        result,
        np.array([0.0, 0.125, 0.25, 0.375]),
    )


def test_time_axis_rejects_invalid_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        time_axis(
            sample_rate=0,
            num_samples=1024,
        )


def test_time_axis_rejects_missing_length():
    with pytest.raises(ValueError, match="exactly one"):
        time_axis(sample_rate=48000)


def test_sine_matches_known_samples():
    result = sine(
        frequency=1.0,
        sample_rate=4,
        duration=1.0,
    )

    expected = np.array([0.0, 1.0, 0.0, -1.0])

    np.testing.assert_allclose(
        result,
        expected,
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ("sample_rate", "duration", "expected_count"),
    [
        (44100, 1.0, 44100),
        (48000, 0.1, 4800),
        (96000, 0.5, 48000),
        (48000, 0.12345, 5926),
    ],
)
def test_sine_shape_and_dtype(
    sample_rate,
    duration,
    expected_count,
):
    result = sine(
        frequency=1000.0,
        sample_rate=sample_rate,
        duration=duration,
    )

    assert result.shape == (expected_count,)
    assert result.dtype == np.float64


def test_sine_accepts_explicit_sample_count():
    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        num_samples=4096,
    )

    assert result.shape == (4096,)


def test_sine_single_sample():
    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        num_samples=1,
        amplitude=0.5,
        phase=np.pi / 2,
    )

    assert result.shape == (1,)
    assert result.dtype == np.float64

    np.testing.assert_allclose(
        result,
        np.array([0.5]),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    ("phase", "expected"),
    [
        (0.0, 0.0),
        (np.pi / 2, 0.5),
        (np.pi, 0.0),
        (-np.pi / 2, -0.5),
        (5 * np.pi / 2, 0.5),
    ],
)
def test_sine_initial_phase(phase, expected):
    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        num_samples=128,
        amplitude=0.5,
        phase=phase,
    )

    assert result[0] == pytest.approx(
        expected,
        rel=0.0,
        abs=1e-15,
    )


@pytest.mark.parametrize("amplitude", [0.0, 0.1, 0.5, 1.0, 2.0, 4.0])
def test_sine_amplitude_scaling(amplitude):
    result = sine(
        frequency=1.0,
        sample_rate=4,
        duration=1.0,
        amplitude=amplitude,
    )

    expected = np.array(
        [
            0.0,
            amplitude,
            0.0,
            -amplitude,
        ]
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=0.0,
        atol=1e-14,
    )


def test_sine_sample_peak_can_be_below_theoretical_peak():
    result = sine(
        frequency=1.0,
        sample_rate=6,
        duration=1.0,
        amplitude=1.0,
    )

    peak = np.max(np.abs(result))

    assert peak == pytest.approx(
        np.sqrt(3.0) / 2.0,
        rel=0.0,
        abs=1e-15,
    )
    assert peak < 1.0


def test_sine_periodicity():
    samples_per_period = 48

    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        num_samples=480,
    )

    np.testing.assert_allclose(
        result[:-samples_per_period],
        result[samples_per_period:],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("amplitude", [0.1, 0.5, 1.0, 2.0])
def test_sine_analytical_rms(amplitude):
    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
        amplitude=amplitude,
    )

    measured_rms = np.sqrt(np.mean(result**2))
    expected_rms = amplitude / np.sqrt(2.0)

    assert measured_rms == pytest.approx(
        expected_rms,
        rel=1e-12,
        abs=1e-15,
    )


def test_sine_has_zero_mean_over_complete_cycles():
    result = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
    )

    assert np.mean(result) == pytest.approx(
        0.0,
        rel=0.0,
        abs=1e-12,
    )


def test_sine_is_deterministic():
    parameters = {
        "frequency": 440.0,
        "sample_rate": 48000,
        "duration": 0.1,
        "amplitude": 0.5,
        "phase": 0.3,
    }

    first = sine(**parameters)
    second = sine(**parameters)

    np.testing.assert_array_equal(first, second)


def test_sine_accepts_numpy_scalars():
    result = sine(
        frequency=np.float64(1.0),
        sample_rate=np.int64(4),
        num_samples=np.int64(4),
        amplitude=np.float32(0.5),
        phase=np.float64(0.0),
    )

    np.testing.assert_allclose(
        result,
        np.array([0.0, 0.5, 0.0, -0.5]),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "frequency",
    [
        0.0,
        -1000.0,
        24000.0,
        24001.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_sine_rejects_invalid_frequency(frequency):
    with pytest.raises(ValueError, match="frequency"):
        sine(
            frequency=frequency,
            sample_rate=48000,
            num_samples=128,
        )


def test_sine_accepts_frequency_below_nyquist():
    result = sine(
        frequency=23999.0,
        sample_rate=48000,
        num_samples=128,
    )

    assert np.all(np.isfinite(result))


@pytest.mark.parametrize(
    "amplitude",
    [-1.0, float("nan"), float("inf"), float("-inf")],
)
def test_sine_rejects_invalid_amplitude(amplitude):
    with pytest.raises(ValueError, match="amplitude"):
        sine(
            frequency=1000.0,
            sample_rate=48000,
            num_samples=128,
            amplitude=amplitude,
        )


@pytest.mark.parametrize(
    "phase",
    [float("nan"), float("inf"), float("-inf")],
)
def test_sine_rejects_invalid_phase(phase):
    with pytest.raises(ValueError, match="phase"):
        sine(
            frequency=1000.0,
            sample_rate=48000,
            num_samples=128,
            phase=phase,
        )


@pytest.mark.parametrize("parameter", ["frequency", "amplitude", "phase"])
@pytest.mark.parametrize(
    "value",
    ["1.0", True, np.bool_(True), 1j],
)
def test_sine_rejects_invalid_parameter_types(parameter, value):
    parameters = {
        "frequency": 1000.0,
        "sample_rate": 48000,
        "num_samples": 128,
    }
    parameters[parameter] = value

    with pytest.raises(TypeError, match=parameter):
        sine(**parameters)


def test_sine_rejects_invalid_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        sine(
            frequency=1000.0,
            sample_rate=0,
            num_samples=128,
        )


def test_sine_rejects_missing_length():
    with pytest.raises(ValueError, match="exactly one"):
        sine(
            frequency=1000.0,
            sample_rate=48000,
        )


@pytest.mark.parametrize(
    ("sample_rate", "duration", "expected_count"),
    [
        (44100, 1.0, 44100),
        (48000, 0.1, 4800),
        (96000, 0.5, 48000),
        (48000, 0.12345, 5926),
    ],
)
def test_silence_shape_and_dtype(
    sample_rate,
    duration,
    expected_count,
):
    result = silence(
        sample_rate=sample_rate,
        duration=duration,
    )

    assert result.shape == (expected_count,)
    assert result.dtype == np.float64


@pytest.mark.parametrize("num_samples", [1, 8, 4096])
def test_silence_contains_only_zeros(num_samples):
    result = silence(
        sample_rate=48000,
        num_samples=num_samples,
    )

    np.testing.assert_array_equal(
        result,
        np.zeros(num_samples, dtype=np.float64),
    )


def test_silence_returns_independent_arrays():
    first = silence(sample_rate=48000, num_samples=8)
    second = silence(sample_rate=48000, num_samples=8)

    first[0] = 1.0

    assert second[0] == 0.0


def test_silence_rejects_invalid_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        silence(
            sample_rate=0,
            num_samples=128,
        )


def test_silence_rejects_missing_length():
    with pytest.raises(ValueError, match="exactly one"):
        silence(sample_rate=48000)


def test_impulse_default_values():
    result = impulse(
        sample_rate=48000,
        num_samples=5,
    )

    expected = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

    np.testing.assert_array_equal(result, expected)

    assert result.dtype == np.float64


@pytest.mark.parametrize("sample_index", [0, 1, 4, 7])
def test_impulse_position(sample_index):
    result = impulse(
        sample_rate=48000,
        num_samples=8,
        sample_index=sample_index,
    )

    assert result[sample_index] == 1.0
    assert np.count_nonzero(result) == 1


@pytest.mark.parametrize(
    "amplitude",
    [-2.0, -0.5, 0.0, 0.5, 1.0, 2.0],
)
def test_impulse_amplitude_scaling(amplitude):
    result = impulse(
        sample_rate=48000,
        num_samples=5,
        sample_index=2,
        amplitude=amplitude,
    )

    expected = np.array(
        [
            0.0,
            0.0,
            amplitude,
            0.0,
            0.0,
        ]
    )

    np.testing.assert_array_equal(result, expected)


def test_impulse_accepts_duration():
    result = impulse(
        sample_rate=48000,
        duration=0.12345,
        sample_index=100,
    )

    assert result.shape == (5926,)
    assert result.dtype == np.float64
    assert result[100] == 1.0
    assert np.count_nonzero(result) == 1


def test_impulse_single_sample():
    result = impulse(
        sample_rate=48000,
        num_samples=1,
    )

    np.testing.assert_array_equal(
        result,
        np.array([1.0]),
    )


def test_impulse_accepts_numpy_scalars():
    result = impulse(
        sample_rate=np.int64(48000),
        num_samples=np.int64(4),
        sample_index=np.int64(2),
        amplitude=np.float32(-0.5),
    )

    np.testing.assert_array_equal(
        result,
        np.array([0.0, 0.0, -0.5, 0.0]),
    )


@pytest.mark.parametrize("num_samples", [1, 16, 128, 4096])
@pytest.mark.parametrize("amplitude", [-2.0, 0.5, 1.0])
def test_impulse_analytical_properties(num_samples, amplitude):
    result = impulse(
        sample_rate=48000,
        num_samples=num_samples,
        amplitude=amplitude,
    )

    energy = np.sum(result**2)
    rms = np.sqrt(np.mean(result**2))
    peak = np.max(np.abs(result))

    assert energy == pytest.approx(amplitude**2)

    assert rms == pytest.approx(
        abs(amplitude) / np.sqrt(num_samples),
        rel=1e-12,
        abs=1e-15,
    )

    assert peak == abs(amplitude)


def test_impulse_convolution_identity():
    signal = np.array([0.5, -0.25, 1.0, -0.75])

    delta = impulse(
        sample_rate=48000,
        num_samples=1,
    )

    result = np.convolve(signal, delta, mode="full")

    np.testing.assert_array_equal(result, signal)


def test_shifted_impulse_delays_signal():
    signal = np.array([0.5, -0.25, 1.0])

    delta = impulse(
        sample_rate=48000,
        num_samples=3,
        sample_index=2,
    )

    result = np.convolve(signal, delta, mode="full")

    expected = np.array(
        [
            0.0,
            0.0,
            0.5,
            -0.25,
            1.0,
        ]
    )

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("sample_index", [-1, 8, 9])
def test_impulse_rejects_out_of_bounds_index(sample_index):
    with pytest.raises(ValueError, match="sample_index"):
        impulse(
            sample_rate=48000,
            num_samples=8,
            sample_index=sample_index,
        )


@pytest.mark.parametrize(
    "sample_index",
    [1.5, 2.0, "2", True, False, np.bool_(True)],
)
def test_impulse_rejects_invalid_index_type(sample_index):
    with pytest.raises(TypeError, match="sample_index"):
        impulse(
            sample_rate=48000,
            num_samples=8,
            sample_index=sample_index,
        )


@pytest.mark.parametrize(
    "amplitude",
    [float("nan"), float("inf"), float("-inf")],
)
def test_impulse_rejects_nonfinite_amplitude(amplitude):
    with pytest.raises(ValueError, match="amplitude"):
        impulse(
            sample_rate=48000,
            num_samples=8,
            amplitude=amplitude,
        )


@pytest.mark.parametrize(
    "amplitude",
    ["1.0", True, np.bool_(True), 1j],
)
def test_impulse_rejects_invalid_amplitude_type(amplitude):
    with pytest.raises(TypeError, match="amplitude"):
        impulse(
            sample_rate=48000,
            num_samples=8,
            amplitude=amplitude,
        )


def test_impulse_rejects_invalid_sample_rate():
    with pytest.raises(ValueError, match="sample_rate"):
        impulse(
            sample_rate=0,
            num_samples=128,
        )


def test_impulse_rejects_missing_length():
    with pytest.raises(ValueError, match="exactly one"):
        impulse(sample_rate=48000)
