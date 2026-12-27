import numpy as np
import pytest

from dsp_lab._validation import _validate_positive_integer, _validate_signal


@pytest.mark.parametrize(
    "value",
    [1, np.int32(8), np.int64(48000), np.uint64(16)],
)
def test_validate_positive_integer_returns_python_int(value):
    result = _validate_positive_integer(value, name="value")

    assert type(result) is int
    assert result == value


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
