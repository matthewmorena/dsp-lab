import numpy as np
import pytest

from dsp_lab.metrics import (
    _validate_signal,
    amplitude_to_db,
    crest_factor,
    db_to_amplitude,
    dc_offset,
    mean_square,
    peak_amplitude,
    rms_amplitude,
    signal_energy,
)
from dsp_lab.signals import impulse, silence, sine


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(8,), (1, 8), (2, 8), (4, 8)])
def test_validate_signal_accepts_valid_arrays(dtype, shape):
    signal = np.full(shape, 0.5, dtype=dtype)

    result = _validate_signal(signal)

    assert result.shape == shape
    assert result.dtype == np.float64

    np.testing.assert_array_equal(result, signal)


def test_validate_signal_promotes_to_float64():
    signal = np.array(
        [0.1, -0.3, 0.7],
        dtype=np.float32,
    )

    result = _validate_signal(signal)

    assert result.dtype == np.float64

    np.testing.assert_array_equal(
        result,
        signal.astype(np.float64),
    )


def test_validate_signal_allows_above_full_scale():
    signal = np.array(
        [
            -4.0,
            -1.5,
            0.0,
            1.5,
            4.0,
        ]
    )

    result = _validate_signal(signal)

    np.testing.assert_array_equal(result, signal)


def test_validate_signal_accepts_read_only_arrays():
    signal = np.array([0.5, -0.5, 1.0])
    signal.setflags(write=False)

    result = _validate_signal(signal)

    np.testing.assert_array_equal(result, signal)


def test_validate_signal_accepts_noncontiguous_arrays():
    original = np.arange(16, dtype=np.float64)
    signal = original[::2]

    assert not signal.flags.c_contiguous

    result = _validate_signal(signal)

    np.testing.assert_array_equal(
        result,
        np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]),
    )


def test_validate_signal_accepts_non_native_byte_order():
    dtype = np.dtype(np.float32).newbyteorder("S")
    signal = np.array([0.5, -0.5, 1.0], dtype=dtype)

    result = _validate_signal(signal)

    assert result.dtype == np.float64

    np.testing.assert_array_equal(
        result,
        np.array([0.5, -0.5, 1.0]),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_validate_signal_does_not_mutate_input(dtype):
    signal = np.array([2.0, -0.5, 1.0], dtype=dtype)
    original = signal.copy()

    _validate_signal(signal)

    np.testing.assert_array_equal(signal, original)
    assert signal.dtype == dtype


@pytest.mark.parametrize(
    "signal",
    [
        None,
        [0.5, -0.5],
        (0.5, -0.5),
        1.0,
        np.float64(1.0),
        "signal",
    ],
)
def test_validate_signal_rejects_invalid_types(signal):
    with pytest.raises(TypeError, match="NumPy array"):
        _validate_signal(signal)


@pytest.mark.parametrize(
    "dtype",
    [
        np.float16,
        np.int16,
        np.int32,
        np.uint32,
        np.complex64,
        np.complex128,
        np.bool_,
        object,
    ],
)
def test_validate_signal_rejects_invalid_dtypes(dtype):
    signal = np.ones(8, dtype=dtype)

    with pytest.raises(TypeError, match="dtype"):
        _validate_signal(signal)


def test_validate_signal_rejects_masked_arrays():
    signal = np.ma.array(
        [0.5, 1.0],
        mask=[False, True],
    )

    with pytest.raises(TypeError, match="masked"):
        _validate_signal(signal)


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (2, 2, 8),
        (1, 2, 2, 8),
    ],
)
def test_validate_signal_rejects_invalid_dimensions(shape):
    signal = np.ones(shape, dtype=np.float64)

    with pytest.raises(ValueError, match="dimensions"):
        _validate_signal(signal)


@pytest.mark.parametrize(
    "shape",
    [
        (0,),
        (1, 0),
        (2, 0),
        (0, 8),
        (0, 0),
    ],
)
def test_validate_signal_rejects_empty_signals(shape):
    signal = np.empty(shape, dtype=np.float64)

    with pytest.raises(ValueError, match="empty"):
        _validate_signal(signal)


@pytest.mark.parametrize("shape", [(1,), (1, 1), (2, 1)])
def test_validate_signal_accepts_single_sample(shape):
    signal = np.ones(shape, dtype=np.float64)

    result = _validate_signal(signal)

    assert result.shape == shape

    np.testing.assert_array_equal(result, signal)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_validate_signal_rejects_nonfinite_samples(value, dtype):
    signal = np.array([0.5, value, -0.5], dtype=dtype)

    with pytest.raises(ValueError, match="finite"):
        _validate_signal(signal)


def test_validate_signal_rejects_invalid_channel():
    signal = np.array(
        [
            [0.5, -0.5, 1.0],
            [0.25, np.nan, 0.25],
        ]
    )

    with pytest.raises(ValueError, match="finite"):
        _validate_signal(signal)


@pytest.mark.parametrize(
    ("amplitude", "expected"),
    [
        (0.01, -40.0),
        (0.1, -20.0),
        (0.5, -6.020599913279624),
        (1.0, 0.0),
        (2.0, 6.020599913279624),
        (10.0, 20.0),
        (-0.5, -6.020599913279624),
        (-1.0, 0.0),
        (-2.0, 6.020599913279624),
    ],
)
def test_amplitude_to_db_known_values(amplitude, expected):
    result = amplitude_to_db(amplitude)

    assert type(result) is float
    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-12,
    )


@pytest.mark.parametrize(
    ("level_db", "expected"),
    [
        (-40.0, 0.01),
        (-20.0, 0.1),
        (-6.020599913279624, 0.5),
        (0.0, 1.0),
        (6.020599913279624, 2.0),
        (20.0, 10.0),
    ],
)
def test_db_to_amplitude_known_values(level_db, expected):
    result = db_to_amplitude(level_db)

    assert type(result) is float
    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize("amplitude", [0.0, -0.0])
def test_amplitude_to_db_zero_returns_negative_infinity(amplitude):
    with np.errstate(all="raise"):
        result = amplitude_to_db(amplitude)

    assert np.isneginf(result)


def test_db_to_amplitude_negative_infinity_returns_zero():
    with np.errstate(all="raise"):
        result = db_to_amplitude(-np.inf)

    assert result == 0.0


def test_amplitude_to_db_array():
    amplitude = np.array(
        [
            [0.1, 1.0],
            [0.01, 10.0],
        ]
    )

    expected = np.array(
        [
            [-20.0, 0.0],
            [-40.0, 20.0],
        ]
    )

    result = amplitude_to_db(amplitude)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    assert result.shape == amplitude.shape
    assert result.dtype == np.float64


def test_db_to_amplitude_array():
    level_db = np.array(
        [
            [-20.0, 0.0],
            [-40.0, 20.0],
        ]
    )

    expected = np.array(
        [
            [0.1, 1.0],
            [0.01, 10.0],
        ]
    )

    result = db_to_amplitude(level_db)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-15,
    )

    assert result.shape == level_db.shape
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
@pytest.mark.parametrize(
    "shape",
    [(), (0,), (1,), (8,), (2, 8), (2, 0), (2, 3, 4)],
)
@pytest.mark.parametrize(
    "dtype",
    [np.int32, np.float32, np.float64],
)
def test_conversion_preserves_array_shape(converter, shape, dtype):
    values = np.ones(shape, dtype=dtype)

    result = converter(values)

    assert isinstance(result, np.ndarray)
    assert result.shape == shape
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
@pytest.mark.parametrize(
    "value",
    [
        1,
        1.0,
        np.int32(1),
        np.int64(1),
        np.float32(1.0),
        np.float64(1.0),
    ],
)
def test_conversion_accepts_real_scalars(converter, value):
    result = converter(value)

    assert type(result) is float


def test_amplitude_to_db_handles_mixed_zero_and_nonzero_values():
    values = np.array([0.0, 0.1, 1.0, -1.0])

    result = amplitude_to_db(values)

    expected = np.array([-np.inf, -20.0, 0.0, 0.0])

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )


def test_db_to_amplitude_handles_mixed_finite_and_infinite_values():
    values = np.array([-np.inf, -20.0, 0.0])

    result = db_to_amplitude(values)

    np.testing.assert_allclose(
        result,
        np.array([0.0, 0.1, 1.0]),
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "amplitude",
    [
        -2.0,
        -0.5,
        0.0,
        0.1,
        0.5,
        1.0,
        2.0,
        1e-200,
        1e200,
    ],
)
def test_amplitude_conversion_round_trip(amplitude):
    result = db_to_amplitude(amplitude_to_db(amplitude))

    assert result == pytest.approx(
        abs(amplitude),
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize(
    "level_db",
    [-120.0, -60.0, -6.0, 0.0, 6.0, 20.0, 120.0],
)
def test_decibel_conversion_round_trip(level_db):
    result = amplitude_to_db(db_to_amplitude(level_db))

    assert result == pytest.approx(
        level_db,
        rel=1e-12,
        abs=1e-12,
    )


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (0.5, 2.0),
        (0.1, 0.1),
        (2.0, 4.0),
        (-0.5, 2.0),
    ],
)
def test_amplitude_to_db_multiplication_property(a, b):
    actual = amplitude_to_db(a * b)

    expected = amplitude_to_db(a) + amplitude_to_db(b)

    assert actual == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-12,
    )


@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
@pytest.mark.parametrize(
    "value",
    [
        None,
        "1.0",
        [1.0, 2.0],
        True,
        np.bool_(True),
        1j,
        np.array([True]),
        np.array([1j]),
        np.array(["1"]),
        np.array([1.0], dtype=object),
        np.ma.array([1.0], mask=[True]),
    ],
)
def test_conversion_rejects_invalid_types(converter, value):
    with pytest.raises(TypeError):
        converter(value)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_amplitude_to_db_rejects_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite"):
        amplitude_to_db(value)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_db_to_amplitude_rejects_invalid_nonfinite_values(value):
    with pytest.raises(ValueError, match="finite"):
        db_to_amplitude(value)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_amplitude_to_db_rejects_nonfinite_arrays(value):
    with pytest.raises(ValueError, match="nonfinite"):
        amplitude_to_db(np.array([0.5, value]))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_db_to_amplitude_rejects_invalid_nonfinite_arrays(value):
    with pytest.raises(ValueError, match="nonfinite"):
        db_to_amplitude(np.array([-20.0, value]))


def test_db_to_amplitude_rejects_overflow():
    with pytest.raises(FloatingPointError):
        db_to_amplitude(8000.0)


def test_db_to_amplitude_rejects_array_overflow():
    with pytest.raises(FloatingPointError):
        db_to_amplitude(np.array([0.0, 8000.0]))


def test_db_to_amplitude_permits_underflow():
    with np.errstate(all="raise"):
        result = db_to_amplitude(-8000.0)

    assert result == 0.0


@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
def test_conversion_rejects_unrepresentable_integer(converter):
    with pytest.raises(FloatingPointError, match="float64"):
        converter(10**400)


@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
def test_conversion_does_not_mutate_input(converter):
    values = np.array([0.1, 0.5, 1.0])
    original = values.copy()

    converter(values)

    np.testing.assert_array_equal(values, original)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble does not have a wider range than float64",
)
@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_conversion_rejects_extended_precision_overflow(
    converter,
    sign,
):
    value = sign * np.finfo(np.longdouble).max

    with pytest.raises(FloatingPointError, match="float64"):
        converter(value)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="longdouble does not have a wider range than float64",
)
@pytest.mark.parametrize(
    "converter",
    [amplitude_to_db, db_to_amplitude],
)
@pytest.mark.parametrize("sign", [-1, 1])
def test_conversion_rejects_extended_precision_array_overflow(
    converter,
    sign,
):
    values = np.array(
        [sign * np.finfo(np.longdouble).max],
        dtype=np.longdouble,
    )

    with pytest.raises(FloatingPointError):
        converter(values)


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([0.0, 0.0, 0.0], 0.0),
        ([0.5, 1.0, 0.25], 1.0),
        ([-0.5, -0.9, -0.1], 0.9),
        ([0.5, -0.9, 0.2], 0.9),
        ([2.0, -4.0, 1.0], 4.0),
        ([-0.5], 0.5),
    ],
)
def test_peak_amplitude_known_values(samples, expected):
    signal = np.array(samples, dtype=np.float64)

    result = peak_amplitude(signal)

    assert type(result) is float
    assert result == expected


def test_peak_amplitude_measures_channels_independently():
    signal = np.array(
        [
            [0.5, -0.8, 0.2],
            [0.1, -0.25, 0.2],
            [0.0, 0.0, 0.0],
        ]
    )

    result = peak_amplitude(signal)

    np.testing.assert_array_equal(
        result,
        np.array([0.8, 0.25, 0.0]),
    )

    assert result.shape == (3,)
    assert result.dtype == np.float64


def test_peak_amplitude_preserves_channel_dimension():
    signal = np.array([[0.5, -0.8, 0.2]])

    result = peak_amplitude(signal)

    assert isinstance(result, np.ndarray)
    assert result.shape == (1,)
    assert result[0] == 0.8


@pytest.mark.parametrize("gain", [-4.0, -0.5, 0.0, 0.5, 4.0])
def test_peak_amplitude_scales_with_absolute_gain(gain):
    signal = np.array([0.5, -0.75, 0.25])

    expected = abs(gain) * peak_amplitude(signal)
    result = peak_amplitude(signal * gain)

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([0.0, 0.0, 0.0], 0.0),
        ([1.0, -1.0], 0.0),
        ([1.0, 0.0, 0.0, 0.0], 0.25),
        ([0.5, 0.5, 0.5], 0.5),
        ([-0.5, -0.5, -0.5], -0.5),
        ([1.0, -0.5, 0.5, 0.0], 0.25),
        ([-2.0], -2.0),
    ],
)
def test_dc_offset_known_values(samples, expected):
    signal = np.array(samples, dtype=np.float64)

    result = dc_offset(signal)

    assert type(result) is float
    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


def test_dc_offset_measures_channels_independently():
    signal = np.array(
        [
            [0.5, 0.5, 0.5],
            [-0.5, -0.5, -0.5],
            [0.0, 0.0, 0.0],
        ]
    )

    result = dc_offset(signal)

    np.testing.assert_array_equal(
        result,
        np.array([0.5, -0.5, 0.0]),
    )

    assert result.shape == (3,)
    assert result.dtype == np.float64


def test_dc_offset_preserves_channel_dimension():
    signal = np.array([[0.25, 0.25, 0.25]])

    result = dc_offset(signal)

    assert isinstance(result, np.ndarray)
    assert result.shape == (1,)
    assert result[0] == 0.25


@pytest.mark.parametrize("gain", [-4.0, -0.5, 0.0, 0.5, 4.0])
def test_dc_offset_scales_with_signed_gain(gain):
    signal = np.array([0.5, -0.25, 0.5])

    expected = gain * dc_offset(signal)
    result = dc_offset(signal * gain)

    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize("amplitude", [-1e308, 1e308])
def test_dc_offset_avoids_intermediate_overflow(amplitude):
    signal = np.array([amplitude, amplitude])

    with np.errstate(all="raise"):
        result = dc_offset(signal)

    assert result == pytest.approx(
        amplitude,
        rel=1e-12,
        abs=0.0,
    )


def test_dc_offset_handles_overflow_and_silence_independently():
    signal = np.array(
        [
            [1e308, 1e308, 1e308],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
        ]
    )

    with np.errstate(all="raise"):
        result = dc_offset(signal)

    np.testing.assert_allclose(
        result,
        np.array([1e308, 0.5, 0.0]),
        rtol=1e-12,
        atol=0.0,
    )


def test_dc_offset_handles_large_cancelling_values():
    signal = np.array(
        [
            1e308,
            1e308,
            -1e308,
            -1e308,
        ]
    )

    with np.errstate(all="raise"):
        result = dc_offset(signal)

    assert result == 0.0


def test_dc_offset_preserves_valid_channel_results():
    signal = np.array(
        [
            [1e308, 1e308, 1e308],
            [1e308, -1e308, 1e-100],
        ]
    )

    result = dc_offset(signal)

    expected = np.array([1e308, 1e-100 / 3.0])

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=0.0,
    )


def test_peak_amplitude_of_sine():
    signal = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
        amplitude=0.5,
    )

    assert peak_amplitude(signal) == pytest.approx(
        0.5,
        rel=1e-12,
        abs=1e-15,
    )


def test_dc_offset_of_unbiased_sine():
    signal = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
    )

    assert dc_offset(signal) == pytest.approx(
        0.0,
        rel=0.0,
        abs=1e-12,
    )


def test_dc_offset_of_biased_sine():
    signal = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
        amplitude=0.5,
    )

    biased = signal + 0.25

    assert dc_offset(biased) == pytest.approx(
        0.25,
        rel=1e-12,
        abs=1e-15,
    )


def test_impulse_peak_and_dc_offset():
    signal = impulse(
        sample_rate=48000,
        num_samples=16,
        amplitude=-2.0,
    )

    assert peak_amplitude(signal) == 2.0
    assert dc_offset(signal) == -2.0 / 16.0


def test_silence_peak_and_dc_offset():
    signal = silence(
        sample_rate=48000,
        num_samples=128,
    )

    assert peak_amplitude(signal) == 0.0
    assert dc_offset(signal) == 0.0


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("channels", [1, 2, 4])
def test_measurement_return_shape(measurement, dtype, channels):
    signal = np.ones((channels, 8), dtype=dtype)

    result = measurement(signal)

    assert isinstance(result, np.ndarray)
    assert result.shape == (channels,)
    assert result.dtype == np.float64


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_measurement_preserves_input(measurement, dtype):
    signal = np.array(
        [
            [0.5, -0.5],
            [0.25, 0.75],
        ],
        dtype=dtype,
    )

    original = signal.copy()

    result = measurement(signal)

    assert result.dtype == np.float64
    assert result.shape == (2,)

    np.testing.assert_array_equal(signal, original)
    assert signal.dtype == dtype


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
def test_measurement_accepts_read_only_noncontiguous_input(
    measurement,
):
    signal = np.linspace(-1.0, 1.0, 16)[::2]
    expected = measurement(signal.copy())

    assert not signal.flags.c_contiguous

    signal.setflags(write=False)

    assert measurement(signal) == pytest.approx(expected)


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
def test_measurement_rejects_nonfinite_input(measurement):
    signal = np.array([0.5, np.nan])

    with pytest.raises(ValueError, match="finite"):
        measurement(signal)


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
def test_measurement_rejects_integer_input(measurement):
    signal = np.array([1, 2, 3])

    with pytest.raises(TypeError, match="dtype"):
        measurement(signal)


@pytest.mark.parametrize(
    "measurement",
    [peak_amplitude, dc_offset, signal_energy, mean_square, rms_amplitude, crest_factor],
)
def test_measurement_rejects_empty_input(measurement):
    signal = np.empty(0, dtype=np.float64)

    with pytest.raises(ValueError, match="empty"):
        measurement(signal)


@pytest.mark.parametrize(
    ("samples", "expected_energy", "expected_mean_square"),
    [
        ([0.0, 0.0], 0.0, 0.0),
        ([1.0, -1.0], 2.0, 1.0),
        ([1.0, 0.0, 0.0, 0.0], 1.0, 0.25),
        ([0.5, -0.5], 0.5, 0.25),
        ([1.0, -0.5, 0.5, 0.0], 1.5, 0.375),
        ([-2.0], 4.0, 4.0),
        ([2.0, -2.0], 8.0, 4.0),
    ],
)
def test_squared_amplitude_measurements(
    samples,
    expected_energy,
    expected_mean_square,
):
    signal = np.array(samples, dtype=np.float64)

    energy = signal_energy(signal)
    power = mean_square(signal)
    rms = rms_amplitude(signal)

    assert type(energy) is float
    assert type(power) is float
    assert type(rms) is float

    assert energy == pytest.approx(
        expected_energy,
        rel=1e-12,
        abs=1e-15,
    )

    assert power == pytest.approx(
        expected_mean_square,
        rel=1e-12,
        abs=1e-15,
    )

    assert rms == pytest.approx(
        np.sqrt(expected_mean_square),
        rel=1e-12,
        abs=1e-15,
    )


def test_squared_amplitude_measurements_multichannel():
    signal = np.array(
        [
            [1.0, -1.0, 0.0, 0.0],
            [0.25, -0.25, 0.25, -0.25],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )

    np.testing.assert_allclose(
        signal_energy(signal),
        np.array([2.0, 0.25, 0.0]),
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        mean_square(signal),
        np.array([0.5, 0.0625, 0.0]),
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        rms_amplitude(signal),
        np.array([1.0 / np.sqrt(2.0), 0.25, 0.0]),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "gain",
    [-4.0, -0.5, 0.0, 0.5, 4.0],
)
def test_squared_amplitude_measurements_gain_scaling(gain):
    signal = np.array([0.5, -0.75, 0.25, -0.125])
    processed = signal * gain

    assert signal_energy(processed) == pytest.approx(gain**2 * signal_energy(signal))

    assert mean_square(processed) == pytest.approx(gain**2 * mean_square(signal))

    assert rms_amplitude(processed) == pytest.approx(abs(gain) * rms_amplitude(signal))


@pytest.mark.parametrize("repetitions", [2, 4, 8])
def test_measurements_of_repeated_signal(repetitions):
    signal = np.array([0.5, -0.75, 0.25, -0.125])
    repeated = np.tile(signal, repetitions)

    assert signal_energy(repeated) == pytest.approx(repetitions * signal_energy(signal))

    assert mean_square(repeated) == pytest.approx(mean_square(signal))

    assert rms_amplitude(repeated) == pytest.approx(rms_amplitude(signal))


@pytest.mark.parametrize(
    "amplitude",
    [1e-200, 1e-100, 1e100, 1e200],
)
def test_rms_amplitude_handles_extreme_magnitudes(amplitude):
    signal = np.array([amplitude, -amplitude])

    with np.errstate(all="raise"):
        result = rms_amplitude(signal)

    assert result == pytest.approx(
        amplitude,
        rel=1e-12,
        abs=0.0,
    )


def test_mean_square_avoids_intermediate_energy_overflow():
    signal = np.array([1e154, 1e154])

    with pytest.raises(FloatingPointError):
        signal_energy(signal)

    with np.errstate(all="raise"):
        result = mean_square(signal)

    assert result == pytest.approx(
        1e308,
        rel=1e-12,
        abs=0.0,
    )


def test_mean_square_avoids_intermediate_square_overflow():
    signal = np.array([1.5e154, 0.0])

    with np.errstate(all="raise"):
        result = mean_square(signal)

    assert result == pytest.approx(
        1.125e308,
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize(
    "measurement",
    [signal_energy, mean_square],
)
def test_squared_measurement_rejects_overflow(measurement):
    signal = np.array([1e200, -1e200])

    with pytest.raises(FloatingPointError):
        measurement(signal)


@pytest.mark.parametrize(
    "measurement",
    [signal_energy, mean_square],
)
def test_squared_measurement_permits_underflow(measurement):
    signal = np.array([1e-200, -1e-200])

    with np.errstate(all="raise"):
        result = measurement(signal)

    assert result == 0.0


def test_signal_energy_preserves_subnormal_result():
    signal = np.full(16, 1e-162, dtype=np.float64)

    with np.errstate(all="raise"):
        result = signal_energy(signal)

    smallest = np.finfo(np.float64).smallest_subnormal

    assert result == 3 * smallest


def test_rms_amplitude_handles_extreme_channels():
    signal = np.array(
        [
            [1e200, -1e200],
            [1e-200, -1e-200],
            [0.0, 0.0],
        ]
    )

    with np.errstate(all="raise"):
        result = rms_amplitude(signal)

    np.testing.assert_allclose(
        result,
        np.array([1e200, 1e-200, 0.0]),
        rtol=1e-12,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "measurement",
    [signal_energy, mean_square],
)
def test_squared_measurement_rejects_overflowing_channel(measurement):
    signal = np.array(
        [
            [0.5, -0.5],
            [1e200, -1e200],
        ]
    )

    with pytest.raises(FloatingPointError):
        measurement(signal)


def test_squared_amplitude_measurements_promote_float32():
    signal = np.array([1e20, -1e20], dtype=np.float32)

    amplitude = float(signal[0])

    with np.errstate(all="raise"):
        energy = signal_energy(signal)
        power = mean_square(signal)
        rms = rms_amplitude(signal)

    assert energy == pytest.approx(
        2.0 * amplitude**2,
        rel=1e-12,
        abs=0.0,
    )

    assert power == pytest.approx(
        amplitude**2,
        rel=1e-12,
        abs=0.0,
    )

    assert rms == pytest.approx(
        amplitude,
        rel=1e-12,
        abs=0.0,
    )


@pytest.mark.parametrize("amplitude", [0.1, 0.5, 1.0, 2.0])
def test_squared_amplitude_measurements_of_sine(amplitude):
    signal = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
        amplitude=amplitude,
    )

    assert signal_energy(signal) == pytest.approx(
        signal.size * amplitude**2 / 2.0,
        rel=1e-12,
    )

    assert mean_square(signal) == pytest.approx(
        amplitude**2 / 2.0,
        rel=1e-12,
    )

    assert rms_amplitude(signal) == pytest.approx(
        amplitude / np.sqrt(2.0),
        rel=1e-12,
    )


@pytest.mark.parametrize("num_samples", [1, 16, 128, 4096])
@pytest.mark.parametrize("amplitude", [-2.0, 0.5, 1.0])
def test_squared_amplitude_measurements_of_impulse(
    num_samples,
    amplitude,
):
    signal = impulse(
        sample_rate=48000,
        num_samples=num_samples,
        amplitude=amplitude,
    )

    assert signal_energy(signal) == pytest.approx(amplitude**2)

    assert mean_square(signal) == pytest.approx(amplitude**2 / num_samples)

    assert rms_amplitude(signal) == pytest.approx(abs(amplitude) / np.sqrt(num_samples))


@pytest.mark.parametrize(
    "measurement",
    [signal_energy, mean_square, rms_amplitude],
)
def test_squared_amplitude_measurement_of_silence(measurement):
    signal = silence(
        sample_rate=48000,
        num_samples=128,
    )

    with np.errstate(all="raise"):
        result = measurement(signal)

    assert result == 0.0


@pytest.mark.parametrize("bias", [-0.5, -0.25, 0.0, 0.25, 0.5])
def test_rms_amplitude_includes_dc_content(bias):
    amplitude = 0.5

    signal = sine(
        frequency=1000.0,
        sample_rate=48000,
        duration=1.0,
        amplitude=amplitude,
    )

    biased = signal + bias

    expected = np.sqrt(amplitude**2 / 2.0 + bias**2)

    assert rms_amplitude(biased) == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([1.0], 1.0),
        ([-2.0], 1.0),
        ([1.0, -1.0], 1.0),
        ([0.5, 0.5, 0.5, 0.5], 1.0),
        ([1.0, 0.0], np.sqrt(2.0)),
        ([1.0, 0.0, 0.0, 0.0], 2.0),
        ([1.0, -0.5, 0.5, 0.0], np.sqrt(8.0 / 3.0)),
    ],
)
@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_known_values(samples, expected, unit):
    signal = np.array(samples, dtype=np.float64)

    if unit == "db":
        expected = 20.0 * np.log10(expected)

    result = crest_factor(signal, unit=unit)

    assert isinstance(result, float)
    assert result == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


def test_crest_factor_defaults_to_linear():
    signal = np.array([1.0, 0.0, 0.0, 0.0])

    assert crest_factor(signal) == 2.0


@pytest.mark.parametrize(
    "gain",
    [-4.0, -0.5, 0.125, 0.5, 4.0],
)
@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_is_invariant_under_gain(gain, unit):
    signal = np.array([0.5, -0.75, 0.25, -0.125])

    assert crest_factor(signal * gain, unit=unit) == pytest.approx(
        crest_factor(signal, unit=unit),
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_of_silence(unit):
    signal = np.zeros(16, dtype=np.float64)

    with np.errstate(all="raise"):
        result = crest_factor(signal, unit=unit)

    assert isinstance(result, float)
    assert np.isnan(result)


@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_measures_channels_independently(unit):
    signal = np.array(
        [
            [1.0, -1.0, 1.0, -1.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    expected = np.array([1.0, 2.0, np.nan])

    if unit == "db":
        expected = 20.0 * np.log10(expected)

    with np.errstate(all="raise"):
        result = crest_factor(signal, unit=unit)

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-12,
        atol=1e-15,
        equal_nan=True,
    )


@pytest.mark.parametrize(
    "amplitude",
    [
        np.finfo(np.float64).smallest_subnormal,
        1e-300,
        1e300,
        np.finfo(np.float64).max,
    ],
)
@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_handles_extreme_magnitudes(
    amplitude,
    unit,
):
    signal = np.array(
        [amplitude, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )

    expected = 2.0 if unit == "linear" else 20.0 * np.log10(2.0)

    assert crest_factor(signal, unit=unit) == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize("unit", ["linear", "db"])
def test_crest_factor_of_sine(unit):
    signal = sine(
        frequency=1000,
        sample_rate=48000,
        num_samples=4800,
        amplitude=0.75,
    )

    expected = np.sqrt(2.0)

    if unit == "db":
        expected = 20.0 * np.log10(expected)

    assert crest_factor(signal, unit=unit) == pytest.approx(
        expected,
        rel=1e-12,
        abs=1e-15,
    )


@pytest.mark.parametrize(
    "unit",
    ["DB", "dB", "decibels", "", "unknown"],
)
def test_crest_factor_rejects_invalid_unit(unit):
    signal = np.ones(8)

    with pytest.raises(ValueError, match="unit"):
        crest_factor(signal, unit=unit)


@pytest.mark.parametrize(
    "unit",
    [None, 1, True, [], np.array(["linear"])],
)
def test_crest_factor_rejects_nonstring_unit(unit):
    signal = np.ones(8)

    with pytest.raises(TypeError, match="unit"):
        crest_factor(signal, unit=unit)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_measurement_relationships(dtype):
    signal = np.array(
        [
            [0.5, -0.75, 0.25, -0.125],
            [1.0, 0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25, 0.25],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=dtype,
    )

    num_samples = signal.shape[-1]

    energy = signal_energy(signal)
    ms = mean_square(signal)
    rms = rms_amplitude(signal)
    peak = peak_amplitude(signal)
    crest = crest_factor(signal)
    crest_db = crest_factor(signal, unit="db")

    np.testing.assert_allclose(
        energy,
        num_samples * ms,
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        rms**2,
        ms,
        rtol=1e-12,
        atol=0.0,
    )

    non_silent = rms != 0.0

    np.testing.assert_allclose(
        crest[non_silent],
        peak[non_silent] / rms[non_silent],
        rtol=1e-12,
        atol=0.0,
    )

    np.testing.assert_allclose(
        crest_db[non_silent],
        amplitude_to_db(peak[non_silent]) - amplitude_to_db(rms[non_silent]),
        rtol=1e-12,
        atol=1e-12,
    )

    assert np.all(np.isnan(crest[~non_silent]))
    assert np.all(np.isnan(crest_db[~non_silent]))


@pytest.mark.parametrize("drive", [0.5, 1.0, 2.0, 4.0])
def test_measurements_describe_peak_matched_saturation(drive):
    amplitude = 0.5

    original = sine(
        frequency=1000,
        sample_rate=48000,
        num_samples=4800,
        amplitude=amplitude,
    )

    processed = amplitude * np.tanh(drive * original / amplitude) / np.tanh(drive)

    assert peak_amplitude(processed) == pytest.approx(
        peak_amplitude(original),
        rel=1e-12,
        abs=1e-15,
    )

    assert rms_amplitude(processed) > rms_amplitude(original)

    assert mean_square(processed) > mean_square(original)

    assert signal_energy(processed) > signal_energy(original)

    assert crest_factor(processed) < crest_factor(original)

    assert crest_factor(
        processed,
        unit="db",
    ) < crest_factor(
        original,
        unit="db",
    )

    assert dc_offset(processed) == pytest.approx(
        0.0,
        abs=1e-12,
    )
