"""Fundamental time-domain audio signal measurements."""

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
