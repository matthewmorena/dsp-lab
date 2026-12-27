import numpy as np
import pytest

from dsp_lab.spectrum import frequency_axis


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
