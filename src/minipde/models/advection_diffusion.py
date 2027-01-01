"""Advección-difusión 1D periódica: u_t + a u_x = ν u_xx en [0, 1).

Semidiscretización con diferencias centradas en M nodos periódicos, h = 1/M:

    U'(t) = A U(t),   A = -a D1 + ν D2.

D1, D2 y A son circulantes, así que los modos de Fourier exp(iθj), con
θ_k = 2πk/M, son sus vectores propios. De ahí salen las expresiones cerradas
de los autovalores y del factor de amplificación de este módulo (deducción en
docs/actividad2_deducciones.md).
"""

import numpy as np
from scipy import sparse
from scipy.linalg import expm


def periodic_grid(M):
    """Nodos x_j = j/M, j = 0..M-1. El punto x = 1 no se incluye: es x = 0."""
    if isinstance(M, bool) or not isinstance(M, (int, np.integer)):
        raise TypeError("M must be an integer")
    if M < 3:
        raise ValueError("at least 3 periodic nodes are required")
    return np.arange(M) / M


def _circulant(M, left, center, right):
    """Matriz con (left, center, right) en las columnas j-1, j, j+1 (módulo M)."""
    j = np.arange(M)
    rows = np.concatenate([j, j, j])
    cols = np.concatenate([(j - 1) % M, j, (j + 1) % M])
    data = np.repeat([left, center, right], M).astype(float)
    return sparse.csr_array((data, (rows, cols)), shape=(M, M))


def periodic_first_derivative(M):
    """(D1 U)_j = (U_{j+1} - U_{j-1}) / (2h), índices módulo M."""
    h = 1.0 / periodic_grid(M).size
    return _circulant(M, -0.5 / h, 0.0, 0.5 / h)


def periodic_second_derivative(M):
    """(D2 U)_j = (U_{j+1} - 2U_j + U_{j-1}) / h², índices módulo M."""
    h = 1.0 / periodic_grid(M).size
    return _circulant(M, 1.0 / h**2, -2.0 / h**2, 1.0 / h**2)


def assemble_advection_diffusion(M, a, nu):
    """A = -a D1 + ν D2 en formato CSR."""
    if nu < 0:
        raise ValueError("nu must be non-negative")
    return sparse.csr_array(
        -a * periodic_first_derivative(M) + nu * periodic_second_derivative(M)
    )


def exact_solution(x, t, modes, a, nu):
    """Suma de modos c·exp(-ν(2πk)²t)·sin(2πk(x - at)); ``modes`` = {k: c}."""
    x = np.asarray(x, float)
    u = np.zeros_like(x)
    for k, c in modes.items():
        w = 2.0 * np.pi * k
        u += c * np.exp(-nu * w**2 * t) * np.sin(w * (x - a * t))
    return u


def semidiscrete_solution(A, U0, t):
    """U(t) = exp(tA) U(0): solución exacta en el tiempo del sistema semidiscreto.

    Es la referencia que separa el error espacial (frente a la solución de la
    EDP) del temporal (de un integrador frente a U(t)).
    """
    dense = A.toarray() if sparse.issparse(A) else np.asarray(A, float)
    return expm(t * dense) @ np.asarray(U0, float)


# ---------------------------------------------------------------------------
# Análisis de von Neumann
# ---------------------------------------------------------------------------


def mesh_parameters(M, dt, a, nu):
    """Parámetro difusivo r = νΔt/h² y número de Courant C = aΔt/h."""
    return nu * dt * M**2, a * dt * M


def eigenvalues(M, a, nu):
    """λ_k = -(4ν/h²) sin²(θ_k/2) - i(a/h) sin θ_k, con θ_k = 2πk/M, k = 0..M-1."""
    theta = 2.0 * np.pi * np.arange(M) / M
    return -4.0 * nu * M**2 * np.sin(theta / 2.0) ** 2 - 1j * a * M * np.sin(theta)


def amplification_explicit_euler(theta, r, C):
    """G(θ) = 1 - 4r sin²(θ/2) - iC sin θ = R_EE(Δt λ(θ))."""
    theta = np.asarray(theta, float)[()]
    return 1.0 - 4.0 * r * np.sin(theta / 2.0) ** 2 - 1j * C * np.sin(theta)


def is_explicit_euler_stable(r, C, tol=1e-12):
    """0 <= r <= 1/2 y C² <= 2r: equivale a |G(θ)| <= 1 para todo θ."""
    return bool(-tol <= r <= 0.5 + tol and C**2 <= 2.0 * r + tol)
