"""Tests for 1-D uniform mesh generation."""

import numpy as np
import pytest

from minipde.mesh import mesh_spacing, uniform_mesh_1d


# ---------------------------------------------------------------------------
# uniform_mesh_1d – basic properties
# ---------------------------------------------------------------------------


def test_mesh_has_correct_number_of_points() -> None:
    """The returned array must contain exactly n_points nodes."""
    x = uniform_mesh_1d(0.0, 1.0, 10)

    assert len(x) == 10


def test_mesh_starts_at_x_start() -> None:
    """The first node must equal x_start."""
    x = uniform_mesh_1d(0.0, 1.0, 5)

    assert x[0] == pytest.approx(0.0)


def test_mesh_ends_at_x_end() -> None:
    """The last node must equal x_end."""
    x = uniform_mesh_1d(0.0, 1.0, 5)

    assert x[-1] == pytest.approx(1.0)


def test_mesh_is_uniformly_spaced() -> None:
    """All consecutive differences must be equal (uniform spacing)."""
    x = uniform_mesh_1d(0.0, 1.0, 11)
    diffs = np.diff(x)

    assert diffs == pytest.approx(np.full(len(diffs), diffs[0]))


def test_mesh_is_sorted_ascending() -> None:
    """Nodes must be in strictly ascending order."""
    x = uniform_mesh_1d(-3.0, 7.0, 20)

    assert np.all(np.diff(x) > 0)


def test_mesh_with_two_points_returns_endpoints() -> None:
    """With n_points=2 the mesh must contain only the two endpoints."""
    x = uniform_mesh_1d(2.0, 5.0, 2)

    assert x == pytest.approx([2.0, 5.0])


def test_mesh_values_match_linspace() -> None:
    """Results must be identical to numpy.linspace for the same arguments."""
    x_start, x_end, n = -1.0, 1.0, 50
    expected = np.linspace(x_start, x_end, n)

    result = uniform_mesh_1d(x_start, x_end, n)

    assert result == pytest.approx(expected)


def test_mesh_returns_ndarray() -> None:
    """The function must return a numpy ndarray."""
    x = uniform_mesh_1d(0.0, 1.0, 5)

    assert isinstance(x, np.ndarray)


# ---------------------------------------------------------------------------
# uniform_mesh_1d – error handling
# ---------------------------------------------------------------------------


def test_mesh_raises_when_x_start_equals_x_end() -> None:
    """Must raise ValueError when x_start == x_end."""
    with pytest.raises(ValueError):
        uniform_mesh_1d(1.0, 1.0, 5)


def test_mesh_raises_when_x_start_greater_than_x_end() -> None:
    """Must raise ValueError when x_start > x_end."""
    with pytest.raises(ValueError):
        uniform_mesh_1d(2.0, 1.0, 5)


def test_mesh_raises_when_n_points_is_one() -> None:
    """Must raise ValueError when n_points < 2."""
    with pytest.raises(ValueError):
        uniform_mesh_1d(0.0, 1.0, 1)


def test_mesh_raises_when_n_points_is_zero() -> None:
    """Must raise ValueError when n_points is zero."""
    with pytest.raises(ValueError):
        uniform_mesh_1d(0.0, 1.0, 0)


# ---------------------------------------------------------------------------
# mesh_spacing – basic properties
# ---------------------------------------------------------------------------


def test_spacing_matches_expected_value() -> None:
    """h must equal (x_end - x_start) / (n_points - 1)."""
    h = mesh_spacing(0.0, 1.0, 5)

    assert h == pytest.approx(0.25)


def test_spacing_is_consistent_with_mesh() -> None:
    """h must equal the actual step size of the corresponding mesh."""
    x_start, x_end, n = 0.0, 2.0, 11
    h = mesh_spacing(x_start, x_end, n)
    x = uniform_mesh_1d(x_start, x_end, n)

    assert h == pytest.approx(x[1] - x[0])


def test_spacing_raises_when_x_start_greater_than_x_end() -> None:
    """Must raise ValueError when x_start >= x_end."""
    with pytest.raises(ValueError):
        mesh_spacing(5.0, 1.0, 10)


def test_spacing_raises_when_n_points_is_one() -> None:
    """Must raise ValueError when n_points < 2."""
    with pytest.raises(ValueError):
        mesh_spacing(0.0, 1.0, 1)
