"""Fundamental time-domain audio signal measurements."""

import math
from numbers import Real
from typing import Literal

import numpy as np
from numpy.typing import NDArray


def _validate_signal(signal: object) -> NDArray[np.float64]:
    """Validate an audio signal and return a double-precision array.

    Accepts nonempty, finite float32 or float64 NumPy arrays
    with one or two dimensions. The last axis represents time.

    The input signal is not mutated.
    """
    if not isinstance(signal, np.ndarray):
        raise TypeError("signal must be a NumPy array")

    if isinstance(signal, np.ma.MaskedArray):
        raise TypeError("masked signal arrays are not supported")

    if signal.dtype.kind != "f" or signal.dtype.itemsize not in (4, 8):
        raise TypeError("signal dtype must be float32 or float64")

    if signal.ndim not in (1, 2):
        raise ValueError("signal must have one or two dimensions")

    if signal.size == 0:
        raise ValueError("signal must not be empty")

    samples = np.asarray(signal, dtype=np.float64)

    if not np.all(np.isfinite(samples)):
        raise ValueError("signal must contain only finite samples")

    return samples


def _validate_conversion_input(
    value: object,
    *,
    allow_negative_infinity: bool = False,
) -> NDArray[np.float64]:
    """Validate numeric input for element-wise level conversions."""
    if isinstance(value, np.ndarray):
        if isinstance(value, np.ma.MaskedArray):
            raise TypeError("masked arrays are not supported")

        if value.dtype.kind not in ("i", "u", "f"):
            raise TypeError("value must have a real numeric dtype")

        array = np.asarray(value)

        valid = np.isfinite(array)

        if allow_negative_infinity:
            valid = valid | np.isneginf(array)

        if not np.all(valid):
            raise ValueError("value contains unsupported nonfinite values")

        with np.errstate(over="raise", under="ignore", invalid="raise"):
            return np.asarray(array, dtype=np.float64)

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError("value must be a real number or numeric NumPy array")

    try:
        scalar = float(value)
    except OverflowError as exc:
        raise FloatingPointError("value exceeds float64 range") from exc

    if math.isinf(scalar) and value != scalar:
        raise FloatingPointError("value exceeds float64 range")

    if not math.isfinite(scalar):
        if not (allow_negative_infinity and scalar == -math.inf):
            raise ValueError("value must be finite")

    return np.asarray(scalar, dtype=np.float64)


def amplitude_to_db(
    amplitude: Real | NDArray,
) -> float | NDArray[np.float64]:
    """Convert linear amplitude magnitude to decibels.

    The conversion uses a unity amplitude reference.
    Zero amplitude maps to negative infinity.

    Parameters
    ----------
    amplitude : real number or ndarray
        Finite linear amplitude values. Negative amplitudes
        are converted using their absolute magnitude.

    Returns
    -------
    float or NDArray[np.float64]
        Amplitude level in decibels. Scalar inputs return
        Python floats. Array inputs preserve their shape.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input contains nonfinite values.
    FloatingPointError
        If numeric conversion exceeds the float64 range.
    """
    values = _validate_conversion_input(amplitude)

    with np.errstate(divide="ignore", invalid="raise", over="raise"):
        result = 20.0 * np.log10(np.abs(values))

    if isinstance(amplitude, np.ndarray):
        return np.asarray(result, dtype=np.float64)

    return float(result)


def db_to_amplitude(
    level_db: Real | NDArray,
) -> float | NDArray[np.float64]:
    """Convert a decibel level to linear amplitude magnitude.

    The conversion uses a unity amplitude reference.
    Negative infinity maps to zero amplitude.

    Parameters
    ----------
    level_db : real number or ndarray
        Level in decibels relative to unity. Negative infinity
        is permitted.

    Returns
    -------
    float or NDArray[np.float64]
        Nonnegative linear amplitude magnitude. Scalar inputs
        return Python floats. Array inputs preserve their shape.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input contains NaN or positive infinity.
    FloatingPointError
        If numeric conversion or the calculated amplitude
        exceeds the float64 range.
    """
    values = _validate_conversion_input(
        level_db,
        allow_negative_infinity=True,
    )

    with np.errstate(over="raise", under="ignore", invalid="raise"):
        result = np.power(10.0, values / 20.0)

    if isinstance(level_db, np.ndarray):
        return np.asarray(result, dtype=np.float64)

    return float(result)


def _format_measurement_result(
    result: np.float64 | NDArray[np.float64],
) -> float | NDArray[np.float64]:
    """Return a Python float for scalar measurement results."""
    if result.ndim == 0:
        return float(result)

    return np.asarray(result, dtype=np.float64)


def peak_amplitude(
    signal: NDArray,
) -> float | NDArray[np.float64]:
    """Measure the maximum absolute sample amplitude.

    Parameters
    ----------
    signal : ndarray
        Nonempty, finite float32 or float64 audio signal
        with time along the last axis.

    Returns
    -------
    float or NDArray[np.float64]
        Sample peak amplitude. Mono inputs return a Python
        float. Multichannel inputs return one value per channel.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input has an invalid shape or nonfinite samples.
    """
    samples = _validate_signal(signal)

    result = np.max(np.abs(samples), axis=-1)

    return _format_measurement_result(result)


def dc_offset(
    signal: NDArray,
) -> float | NDArray[np.float64]:
    """Measure the arithmetic mean of sample amplitudes.

    Parameters
    ----------
    signal : ndarray
        Nonempty, finite float32 or float64 audio signal
        with time along the last axis.

    Returns
    -------
    float or NDArray[np.float64]
        Signed DC offset. Mono inputs return a Python float.
        Multichannel inputs return one value per channel.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input has an invalid shape or nonfinite samples.
    FloatingPointError
        If the fallback calculation exceeds numerical limits.

    Notes
    -----
    A peak-scaled calculation is used when necessary to
    avoid intermediate overflow during accumulation.
    """
    samples = _validate_signal(signal)

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = np.mean(samples, axis=-1)

    finite = np.isfinite(result)

    if not np.all(finite):
        scale = np.max(
            np.abs(samples),
            axis=-1,
            keepdims=True,
        )

        with np.errstate(over="raise", invalid="raise", under="ignore"):
            normalized = np.divide(
                samples,
                scale,
                out=np.zeros_like(samples),
                where=scale != 0.0,
            )

            fallback = np.mean(normalized, axis=-1) * scale[..., 0]

        result = np.where(finite, result, fallback)

    return _format_measurement_result(result)


def _scaled_sum_squares(
    samples: NDArray[np.float64],
) -> tuple[
    np.float64 | NDArray[np.float64],
    np.float64 | NDArray[np.float64],
]:
    """Calculate per-channel peak and scaled sum of squares.

    Expects an already validated double-precision signal.
    All-zero channels produce a peak and sum of squares of zero.
    """
    scale = np.max(
        np.abs(samples),
        axis=-1,
        keepdims=True,
    )

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        normalized = np.divide(
            samples,
            scale,
            out=np.zeros_like(samples),
            where=scale != 0.0,
        )

        sum_squares = np.sum(
            normalized**2,
            axis=-1,
        )

    return scale[..., 0], sum_squares


def signal_energy(
    signal: NDArray,
) -> float | NDArray[np.float64]:
    """Measure total discrete-time signal energy.

    Parameters
    ----------
    signal : ndarray
        Nonempty, finite float32 or float64 audio signal
        with time along the last axis.

    Returns
    -------
    float or NDArray[np.float64]
        Sum of squared sample amplitudes. Mono inputs return
        a Python float. Multichannel inputs return one value
        per channel.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input has an invalid shape or nonfinite samples.
    FloatingPointError
        If the calculated energy exceeds numerical limits.
    """
    samples = _validate_signal(signal)

    scale, sum_squares = _scaled_sum_squares(samples)

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        result = scale * (scale * sum_squares)

    return _format_measurement_result(result)


def mean_square(
    signal: NDArray,
) -> float | NDArray[np.float64]:
    """Measure mean squared sample amplitude.

    Parameters
    ----------
    signal : ndarray
        Nonempty, finite float32 or float64 audio signal
        with time along the last axis.

    Returns
    -------
    float or NDArray[np.float64]
        Mean squared sample amplitude. Mono inputs return
        a Python float. Multichannel inputs return one value
        per channel.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input has an invalid shape or nonfinite samples.
    FloatingPointError
        If the calculated mean square exceeds numerical limits.
    """
    samples = _validate_signal(signal)

    scale, sum_squares = _scaled_sum_squares(samples)

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        normalized_mean_square = sum_squares / samples.shape[-1]

        result = scale * (scale * normalized_mean_square)

    return _format_measurement_result(result)


def rms_amplitude(
    signal: NDArray,
) -> float | NDArray[np.float64]:
    """Measure root mean square sample amplitude.

    Parameters
    ----------
    signal : ndarray
        Nonempty, finite float32 or float64 audio signal
        with time along the last axis.

    Returns
    -------
    float or NDArray[np.float64]
        RMS amplitude, including DC content. Mono inputs
        return a Python float. Multichannel inputs return
        one value per channel.

    Raises
    ------
    TypeError
        If the input has an unsupported type or dtype.
    ValueError
        If the input has an invalid shape or nonfinite samples.
    FloatingPointError
        If the calculation exceeds numerical limits.
    """
    samples = _validate_signal(signal)

    scale, sum_squares = _scaled_sum_squares(samples)

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        normalized_mean_square = sum_squares / samples.shape[-1]

        result = scale * np.sqrt(normalized_mean_square)

    return _format_measurement_result(result)


def crest_factor(
    signal: NDArray,
    *,
    unit: Literal["linear", "db"] = "linear",
) -> float | NDArray[np.float64]:
    """Measure the peak-to-RMS ratio independently per channel.

    Returns the linear ratio by default, or its equivalent
    in decibels when unit="db".

    Silent channels return NaN because their crest factor
    is undefined.
    """
    if not isinstance(unit, str):
        raise TypeError("unit must be a string")

    if unit not in ("linear", "db"):
        raise ValueError("unit must be 'linear' or 'db'")

    samples = _validate_signal(signal)
    _, sum_squares = _scaled_sum_squares(samples)

    with np.errstate(
        over="raise",
        invalid="raise",
        under="ignore",
    ):
        squared_ratio = np.divide(
            samples.shape[-1],
            sum_squares,
            out=np.full_like(
                sum_squares,
                np.nan,
                dtype=np.float64,
            ),
            where=sum_squares != 0.0,
        )

        if unit == "db":
            result = 10.0 * np.log10(squared_ratio)
        else:
            result = np.sqrt(squared_ratio)

    return _format_measurement_result(result)
