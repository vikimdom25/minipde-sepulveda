"""Tests for finite-difference operators (operators.py)."""

from __future__ import annotations

import numpy as np
import pytest

from minipde.mesh import mesh_spacing, uniform_mesh_1d
from minipde.operators import diff1, diff2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mesh(n: int, x0: float = 0.0, x1: float = 1.0):
    """Return (x, h) for a uniform mesh with n points on [x0, x1]."""
    x = uniform_mesh_1d(x0, x1, n)
    h = mesh_spacing(x0, x1, n)
    return x, h


# ---------------------------------------------------------------------------
# diff1 – exactitud en polinomios
# ---------------------------------------------------------------------------


def test_diff1_exact_for_linear() -> None:
    """diff1 must be exact for f(x) = a*x + b (any n >= 3)."""
    x, h = _make_mesh(20)
    u = 3.0 * x + 7.0        # f'(x) = 3  everywhere
    expected = np.full_like(u, 3.0)

    result = diff1(u, h)

    assert result == pytest.approx(expected, abs=1e-12)


def test_diff1_exact_for_quadratic_interior() -> None:
    """Centered diff1 must be exact for f(x) = x**2 at interior nodes."""
    x, h = _make_mesh(30)
    u = x ** 2                # f'(x) = 2x
    expected = 2.0 * x

    result = diff1(u, h)

    # La diferencia centrada es exacta en interiores para cuadráticas
    assert result[1:-1] == pytest.approx(expected[1:-1], abs=1e-12)


def test_diff1_boundary_order_left() -> None:
    """Forward scheme at left boundary must be exact for f(x) = x**2."""
    x, h = _make_mesh(30)
    u = x ** 2
    expected_left = 2.0 * x[0]   # f'(x0) = 2 x0

    result = diff1(u, h)

    assert result[0] == pytest.approx(expected_left, abs=1e-12)


def test_diff1_boundary_order_right() -> None:
    """Backward scheme at right boundary must be exact for f(x) = x**2."""
    x, h = _make_mesh(30)
    u = x ** 2
    expected_right = 2.0 * x[-1]  # f'(x_n) = 2 x_n

    result = diff1(u, h)

    assert result[-1] == pytest.approx(expected_right, abs=1e-12)


# ---------------------------------------------------------------------------
# diff1 – convergencia O(h**2) con f(x) = sin(x)
# ---------------------------------------------------------------------------


def test_diff1_converges_at_order_two() -> None:
    """Global error of diff1 must decrease as O(h**2) for f(x) = sin(x)."""
    errors = []
    ns = [20, 40, 80]
    for n in ns:
        x, h = _make_mesh(n, 0.0, np.pi)
        u = np.sin(x)
        du_exact = np.cos(x)
        err = np.max(np.abs(diff1(u, h) - du_exact))
        errors.append(err)

    # Al duplicar n (dividir h a la mitad) el error debe caer ~4 veces
    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]

    assert ratio_1 == pytest.approx(4.0, rel=0.15)
    assert ratio_2 == pytest.approx(4.0, rel=0.15)


# ---------------------------------------------------------------------------
# diff1 – propiedades del arreglo resultado
# ---------------------------------------------------------------------------


def test_diff1_output_shape_matches_input() -> None:
    """diff1 must return an array with the same shape as u."""
    x, h = _make_mesh(15)
    u = np.sin(x)

    result = diff1(u, h)

    assert result.shape == u.shape


# ---------------------------------------------------------------------------
# diff1 – validación de argumentos
# ---------------------------------------------------------------------------


def test_diff1_raises_for_less_than_3_points() -> None:
    """Must raise ValueError when len(u) < 3."""
    with pytest.raises(ValueError):
        diff1(np.array([1.0, 2.0]), h=0.5)


def test_diff1_raises_for_non_positive_h() -> None:
    """Must raise ValueError when h <= 0."""
    u = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        diff1(u, h=0.0)
    with pytest.raises(ValueError):
        diff1(u, h=-1.0)


def test_diff1_raises_for_2d_array() -> None:
    """Must raise ValueError when u is not 1-D."""
    with pytest.raises(ValueError):
        diff1(np.ones((3, 3)), h=0.1)


# ---------------------------------------------------------------------------
# diff2 – exactitud en polinomios
# ---------------------------------------------------------------------------


def test_diff2_exact_for_quadratic() -> None:
    """diff2 must be exact for f(x) = x**2 (f'' = 2) at all nodes."""
    x, h = _make_mesh(30)
    u = x ** 2
    expected = np.full_like(u, 2.0)

    result = diff2(u, h)

    assert result == pytest.approx(expected, abs=1e-10)


def test_diff2_exact_for_cubic_interior() -> None:
    """Centered diff2 must be exact for f(x) = x**3 at interior nodes."""
    x, h = _make_mesh(50)
    u = x ** 3                # f''(x) = 6x
    expected = 6.0 * x

    result = diff2(u, h)

    assert result[1:-1] == pytest.approx(expected[1:-1], abs=1e-10)


def test_diff2_boundary_left_exact_for_cubic() -> None:
    """Forward scheme at left boundary must be exact for f(x) = x**3."""
    x, h = _make_mesh(50, 1.0, 2.0)
    u = x ** 3
    expected_left = 6.0 * x[0]

    result = diff2(u, h)

    assert result[0] == pytest.approx(expected_left, abs=1e-10)


def test_diff2_boundary_right_exact_for_cubic() -> None:
    """Backward scheme at right boundary must be exact for f(x) = x**3."""
    x, h = _make_mesh(50, 1.0, 2.0)
    u = x ** 3
    expected_right = 6.0 * x[-1]

    result = diff2(u, h)

    assert result[-1] == pytest.approx(expected_right, abs=1e-10)


# ---------------------------------------------------------------------------
# diff2 – convergencia O(h**2) con f(x) = sin(x)
# ---------------------------------------------------------------------------


def test_diff2_converges_at_order_two() -> None:
    """Global error of diff2 must decrease as O(h**2) for f(x) = sin(x).

    Se usan mallas finas (n >= 40) para verificar la tasa asintótica, ya
    que con mallas muy gruesas el error en los bordes puede dominar y
    producir una tasa aparente distinta a 4.
    """
    errors = []
    ns = [40, 80, 160]
    for n in ns:
        x, h = _make_mesh(n, 0.0, np.pi)
        u = np.sin(x)
        d2u_exact = -np.sin(x)   # f''(x) = -sin(x)
        err = np.max(np.abs(diff2(u, h) - d2u_exact))
        errors.append(err)

    ratio_1 = errors[0] / errors[1]
    ratio_2 = errors[1] / errors[2]

    assert ratio_1 == pytest.approx(4.0, rel=0.15)
    assert ratio_2 == pytest.approx(4.0, rel=0.15)


# ---------------------------------------------------------------------------
# diff2 – propiedades del arreglo resultado
# ---------------------------------------------------------------------------


def test_diff2_output_shape_matches_input() -> None:
    """diff2 must return an array with the same shape as u."""
    x, h = _make_mesh(20)
    u = np.sin(x)

    result = diff2(u, h)

    assert result.shape == u.shape


# ---------------------------------------------------------------------------
# diff2 – validación de argumentos
# ---------------------------------------------------------------------------


def test_diff2_raises_for_less_than_4_points() -> None:
    """Must raise ValueError when len(u) < 4."""
    with pytest.raises(ValueError):
        diff2(np.array([1.0, 2.0, 3.0]), h=0.5)


def test_diff2_raises_for_non_positive_h() -> None:
    """Must raise ValueError when h <= 0."""
    u = np.array([1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError):
        diff2(u, h=0.0)
    with pytest.raises(ValueError):
        diff2(u, h=-0.1)


def test_diff2_raises_for_2d_array() -> None:
    """Must raise ValueError when u is not 1-D."""
    with pytest.raises(ValueError):
        diff2(np.ones((4, 4)), h=0.1)
