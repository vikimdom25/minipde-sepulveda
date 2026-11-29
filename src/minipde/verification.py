"""Utilidades de verificación numérica: normas de error, residuo y orden observado."""

import numpy as np


def max_error(numerical, exact):
    """Error en norma infinito: max_i |numerical_i - exact_i|."""
    a, b = np.asarray(numerical, float), np.asarray(exact, float)
    if a.shape != b.shape:
        raise ValueError("arrays must have the same shape")
    return float(np.max(np.abs(a - b)))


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


def relative_residual(A, x, b):
    """Residuo relativo ||b - A x||_2 / ||b||_2 (absoluto si b = 0).

    ``A`` puede ser una matriz densa o dispersa (cualquier objeto con ``@``).
    """
    r = np.asarray(b, float) - A @ np.asarray(x, float)
    den = np.linalg.norm(b)
    return float(np.linalg.norm(r) / (den if den else 1.0))


def observed_order(h, error):
    """Orden observado entre mallas consecutivas.

    p_k = log(E_k / E_{k+1}) / log(h_k / h_{k+1}); con h_{k+1} = h_k / 2 se
    reduce a log2(E_k / E_{k+1}). Devuelve un vector de tamaño len(h) - 1.
    """
    h, e = np.asarray(h, float), np.asarray(error, float)
    if h.ndim != 1 or e.shape != h.shape or h.size < 2 or np.any(h <= 0) or np.any(e <= 0):
        raise ValueError("positive compatible refinement data required")
    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
