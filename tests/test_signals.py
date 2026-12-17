import numpy as np
import pytest

from dsp_lab.signals import _resolve_num_samples, time_axis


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


@pytest.mark.parametrize("num_samples", [1.5, 4096.0, "4096", True])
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


@pytest.mark.parametrize("duration", ["1.0", True, 1j])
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
