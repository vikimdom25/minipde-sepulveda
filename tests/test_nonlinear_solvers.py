import numpy as np
from minipde import newton_scalar, newton_system, uniform_grid, max_error
from minipde.nonlinear_poisson import manufactured_source, nonlinear_poisson_residual, nonlinear_poisson_jacobian


def test_newton_scalar():
    r = newton_scalar(lambda x: x*x - 2.0, lambda x: 2.0*x, 1.0)
    assert r.converged
    assert abs(r.x[0] - np.sqrt(2.0)) < 1e-10


def test_newton_system():
    F = lambda z: np.array([z[0]**2 + z[1]**2 - 1.0, z[0] - z[1]])
    J = lambda z: np.array([[2*z[0], 2*z[1]], [1.0, -1.0]])
    r = newton_system(F, np.array([0.8, 0.4]), J)
    assert r.converged
    assert np.linalg.norm(F(r.x)) < 1e-9


def test_nonlinear_poisson_manufactured_solution():
    reaction = 5.0
    x = uniform_grid(0.0, 1.0, 41)
    source = lambda z: manufactured_source(z, reaction)
    F = lambda u: nonlinear_poisson_residual(u, x, source, reaction)
    J = lambda u: nonlinear_poisson_jacobian(u, x, reaction)
    r = newton_system(F, np.zeros_like(x), J, atol=1e-11, rtol=1e-10)
    assert r.converged
    assert max_error(r.x, np.sin(np.pi*x)) < 1e-3
