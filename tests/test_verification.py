"""Tests for numerical verification utilities (verification.py)."""

from __future__ import annotations

import numpy as np
import pytest

from minipde.verification import max_error, observed_order


# ---------------------------------------------------------------------------
# max_error – comportamiento básico
# ---------------------------------------------------------------------------


def test_max_error_returns_zero_for_identical_arrays() -> None:
    """max_error must return 0 when both arrays are equal."""
    a = np.array([1.0, 2.0, 3.0])

    result = max_error(a, a)

    assert result == 0.0


def test_max_error_returns_correct_value() -> None:
    """max_error must return the largest absolute difference."""
    numerical = np.array([1.0, 2.1, 3.0])
    exact = np.array([1.0, 2.0, 3.0])

    result = max_error(numerical, exact)

    assert result == pytest.approx(0.1)


def test_max_error_works_with_negative_differences() -> None:
    """max_error must handle negative differences correctly (uses abs)."""
    numerical = np.array([0.9, 2.0, 3.0])
    exact = np.array([1.0, 2.0, 3.0])

    result = max_error(numerical, exact)

    assert result == pytest.approx(0.1)


def test_max_error_accepts_list_inputs() -> None:
    """max_error must accept plain Python lists as input."""
    result = max_error([1.0, 2.0, 3.1], [1.0, 2.0, 3.0])

    assert result == pytest.approx(0.1)


def test_max_error_returns_float() -> None:
    """max_error must return a Python float, not a numpy scalar."""
    result = max_error([1.0, 2.0], [1.0, 2.0])

    assert isinstance(result, float)


# ---------------------------------------------------------------------------
# max_error – validación de argumentos
# ---------------------------------------------------------------------------


def test_max_error_raises_for_shape_mismatch() -> None:
    """Must raise ValueError when arrays have different shapes."""
    with pytest.raises(ValueError):
        max_error([1.0, 2.0], [1.0, 2.0, 3.0])


# ---------------------------------------------------------------------------
# observed_order – comportamiento básico
# ---------------------------------------------------------------------------


def test_observed_order_exact_order_two() -> None:
    """observed_order must recover order 2 for errors that scale as h**2."""
    h = np.array([0.1, 0.05, 0.025])
    e = h ** 2                    # error exactamente proporcional a h**2

    orders = observed_order(h, e)

    assert orders == pytest.approx(np.full(len(orders), 2.0), abs=1e-10)


def test_observed_order_exact_order_one() -> None:
    """observed_order must recover order 1 for errors that scale as h."""
    h = np.array([0.2, 0.1, 0.05, 0.025])
    e = h                         # error proporcional a h

    orders = observed_order(h, e)

    assert orders == pytest.approx(np.full(len(orders), 1.0), abs=1e-10)


def test_observed_order_output_length() -> None:
    """observed_order must return an array of length len(h) - 1."""
    h = np.array([0.4, 0.2, 0.1, 0.05])
    e = h ** 2

    orders = observed_order(h, e)

    assert len(orders) == len(h) - 1


def test_observed_order_with_two_refinements() -> None:
    """observed_order must work with exactly 2 refinement levels."""
    h = np.array([0.1, 0.05])
    e = h ** 3

    orders = observed_order(h, e)

    assert orders == pytest.approx([3.0], abs=1e-10)


# ---------------------------------------------------------------------------
# observed_order – validación de argumentos
# ---------------------------------------------------------------------------


def test_observed_order_raises_for_non_1d_h() -> None:
    """Must raise ValueError when h is not 1-D."""
    with pytest.raises(ValueError):
        observed_order(np.ones((2, 2)), np.ones(4))


def test_observed_order_raises_for_shape_mismatch() -> None:
    """Must raise ValueError when h and error have different shapes."""
    with pytest.raises(ValueError):
        observed_order(np.array([0.1, 0.05]), np.array([1e-2, 2.5e-3, 6e-4]))


def test_observed_order_raises_for_single_point() -> None:
    """Must raise ValueError when h has fewer than 2 elements."""
    with pytest.raises(ValueError):
        observed_order(np.array([0.1]), np.array([1e-2]))


def test_observed_order_raises_for_non_positive_h() -> None:
    """Must raise ValueError when any h value is <= 0."""
    with pytest.raises(ValueError):
        observed_order(np.array([0.1, 0.0]), np.array([1e-2, 2.5e-3]))


def test_observed_order_raises_for_non_positive_error() -> None:
    """Must raise ValueError when any error value is <= 0."""
    with pytest.raises(ValueError):
        observed_order(np.array([0.1, 0.05]), np.array([1e-2, 0.0]))
