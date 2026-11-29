import numpy as np
import pytest

from minipde import assemble_poisson_1d, max_error, solve_linear_system, uniform_grid
from minipde.linear_solvers import thomas


def src(x): return np.pi**2*np.sin(np.pi*x)
@pytest.mark.parametrize('method',['sparse_direct','thomas','jacobi','gauss_seidel'])
def test_poisson(method):
    x=uniform_grid(0,1,41); A,b=assemble_poisson_1d(x,src,sparse=True)
    r=solve_linear_system(A,b,method=method,tol=1e-9,maxiter=20000)
    assert r.converged
    assert r.residual_history[-1] < 1e-8
    assert max_error(r.x,np.sin(np.pi*x)) < 1e-3


# --- Algoritmo de Thomas: exactitud y validación -----------------------------


@pytest.mark.parametrize("n", [1, 2, 7, 50])
def test_thomas_matches_dense_solve(n):
    rng = np.random.default_rng(n)
    lower, upper = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
    diag = 3.0 + rng.uniform(0, 1, n)  # diagonal dominante
    b = rng.standard_normal(n)
    A = np.diag(diag) + np.diag(lower, -1) + np.diag(upper, 1)
    np.testing.assert_allclose(thomas(lower, diag, upper, b), np.linalg.solve(A, b), rtol=1e-12)


def test_thomas_does_not_modify_inputs():
    lower, diag, upper, b = np.ones(3), 4 * np.ones(4), np.ones(3), np.ones(4)
    copies = [v.copy() for v in (lower, diag, upper, b)]
    thomas(lower, diag, upper, b)
    for v, c in zip((lower, diag, upper, b), copies):
        np.testing.assert_array_equal(v, c)


@pytest.mark.parametrize(
    "sizes", [(4, 4, 3, 4), (3, 4, 4, 4), (3, 4, 3, 5), (3, 4, 3, 3)]
)
def test_thomas_rejects_inconsistent_sizes(sizes):
    nl, nd, nu, nb = sizes
    with pytest.raises(ValueError):
        thomas(np.ones(nl), 4 * np.ones(nd), np.ones(nu), np.ones(nb))


def test_thomas_rejects_non_finite_values():
    with pytest.raises(ValueError):
        thomas(np.ones(2), np.array([4.0, np.nan, 4.0]), np.ones(2), np.ones(3))


@pytest.mark.parametrize("diag", [[0.0, 4.0, 4.0], [1.0, 1.0, 4.0]])
def test_thomas_detects_zero_pivot(diag):
    # Segundo caso: el pivote se anula durante la eliminación (1 - 1*1/1 = 0).
    with pytest.raises(np.linalg.LinAlgError):
        thomas(np.ones(2), np.array(diag), np.ones(2), np.ones(3))
