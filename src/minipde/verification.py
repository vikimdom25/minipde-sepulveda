"""Numerical verification utilities."""
import numpy as np


def max_error(numerical, exact):
    a, b = np.asarray(numerical, float), np.asarray(exact, float)
    if a.shape != b.shape: raise ValueError("arrays must have the same shape")
    return float(np.max(np.abs(a-b)))

def relative_residual(A,x,b):
    r=np.asarray(b)-A@np.asarray(x)
    den=np.linalg.norm(b)
    return float(np.linalg.norm(r)/(den if den else 1.0))


def l2_error(x, numerical, exact):
    """Norma L2 discreta del error con pesos trapezoidales.

    ||e||_{2,h} = sqrt(sum_i w_i e_i^2), w_0 = w_M = dx/2, w_i = dx en el resto.
    Aproxima la norma continua en L2(0, L), así que es comparable entre mallas.
    """
    x = np.asarray(x, float)
    e = np.asarray(numerical, float) - np.asarray(exact, float)
    if x.ndim != 1 or x.size < 2 or e.shape != x.shape:
        raise ValueError("x, numerical and exact must be 1D arrays of the same size")
    dx = np.diff(x)
    weights = np.zeros_like(x)
    weights[:-1] += 0.5 * dx
    weights[1:] += 0.5 * dx
    return float(np.sqrt(np.sum(weights * e * e)))


def observed_order(h, error):
    h, e = np.asarray(h, float), np.asarray(error, float)
    if h.ndim != 1 or e.shape != h.shape or h.size < 2 or np.any(h <= 0) or np.any(e <= 0):
        raise ValueError("positive compatible refinement data required")
    return np.log(e[:-1]/e[1:]) / np.log(h[:-1]/h[1:])
