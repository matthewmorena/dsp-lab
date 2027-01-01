"""Tests for visualization utilities."""

import pytest
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from dsp_lab.visualization import _resolve_axes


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
