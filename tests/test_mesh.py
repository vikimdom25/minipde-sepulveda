import numpy as np
import pytest

from minipde.mesh import uniform_grid, uniform_spacing


def test_grid():
    x=uniform_grid(-1,2,7); assert x.size==7 and np.allclose(np.diff(x),.5)
@pytest.mark.parametrize("a,b,n",[(0,1,1),(1,0,5),(1,1,5)])
def test_bad_grid(a,b,n):
    with pytest.raises(ValueError): uniform_grid(a,b,n)


# --- uniform_spacing ----------------------------------------------------------


@pytest.mark.parametrize("length,n", [(1.0, 21), (2.0e-3, 161), (2.0e-3, 1_000_001), (1.0e3, 10)])
def test_uniform_spacing_accepts_linspace_at_any_scale(length, n):
    # Regresión: con tolerancia relativa al paso, L = 2 mm y N = 10^6 se rechazaba.
    x = uniform_grid(0.0, length, n)
    assert uniform_spacing(x) == pytest.approx(length / (n - 1), rel=1e-15)


def test_uniform_spacing_rejects_non_uniform_grid():
    x = uniform_grid(0.0, 1.0, 11)
    x[5] += 1e-6
    with pytest.raises(ValueError):
        uniform_spacing(x)


@pytest.mark.parametrize(
    "x", [[0.0, 1.0, 0.5], [0.0, 0.0, 1.0], [0.0, np.nan, 1.0], [[0.0, 1.0]], [0.0]]
)
def test_uniform_spacing_rejects_invalid_grids(x):
    with pytest.raises(ValueError):
        uniform_spacing(np.array(x))
