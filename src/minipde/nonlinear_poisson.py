"""Problema no lineal 1D: -u'' + lambda*u^3 = f, con Dirichlet."""
from __future__ import annotations
import numpy as np
from scipy.sparse import diags, lil_matrix


def manufactured_source(x, reaction=10.0):
    """Fuente para la solución exacta u(x)=sin(pi*x)."""
    u = np.sin(np.pi * np.asarray(x, dtype=float))
    return np.pi**2 * u + reaction * u**3


def nonlinear_poisson_residual(u, x, source, reaction=10.0, left=0.0, right=0.0):
    """Construye F(u)=0 para -u'' + reaction*u^3 = source."""
    u = np.asarray(u, dtype=float)
    x = np.asarray(x, dtype=float)
    h = x[1] - x[0]
    f = np.asarray(source(x), dtype=float)
    r = np.empty_like(u)
    r[0] = u[0] - left
    r[-1] = u[-1] - right
    r[1:-1] = (-u[:-2] + 2.0*u[1:-1] - u[2:]) / h**2 + reaction*u[1:-1]**3 - f[1:-1]
    return r


def nonlinear_poisson_jacobian(u, x, reaction=10.0):
    """Jacobiano disperso analítico del residuo no lineal."""
    u = np.asarray(u, dtype=float)
    x = np.asarray(x, dtype=float)
    h = x[1] - x[0]
    n = u.size
    main = 2.0 / h**2 + 3.0 * reaction * u**2
    lower = -np.ones(n - 1) / h**2
    upper = -np.ones(n - 1) / h**2
    jac = lil_matrix(diags([lower, main, upper], [-1, 0, 1], format="lil"))
    jac[0, :] = 0.0
    jac[0, 0] = 1.0
    jac[-1, :] = 0.0
    jac[-1, -1] = 1.0
    return jac.tocsr()
