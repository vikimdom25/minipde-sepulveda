"""Solvers docentes para ecuaciones y sistemas no lineales."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

Array = np.ndarray


@dataclass
class NonlinearResult:
    """Resultado y diagnóstico de un proceso iterativo no lineal."""

    x: Array
    converged: bool
    iterations: int
    residual_history: list[float]
    step_history: list[float]
    damping_history: list[float]
    message: str


def _norm(v: Array) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=float)))


def finite_difference_jacobian(
    residual: Callable[[Array], Array], x: Array, relative_step: float | None = None
) -> Array:
    """Aproxima el Jacobiano por diferencias progresivas escaladas."""
    x = np.asarray(x, dtype=float)
    f0 = np.asarray(residual(x), dtype=float)
    if f0.ndim != 1 or x.ndim != 1 or f0.size != x.size:
        raise ValueError("residual(x) debe devolver un vector del mismo tamaño que x")
    eps = np.sqrt(np.finfo(float).eps) if relative_step is None else relative_step
    jac = np.empty((x.size, x.size), dtype=float)
    for j in range(x.size):
        h = eps * max(1.0, abs(x[j]))
        xp = x.copy()
        xp[j] += h
        jac[:, j] = (np.asarray(residual(xp), dtype=float) - f0) / h
    return jac


def newton_scalar(
    function: Callable[[float], float],
    derivative: Callable[[float], float],
    x0: float,
    *,
    atol: float = 1.0e-12,
    rtol: float = 1.0e-10,
    xtol: float = 1.0e-12,
    maxiter: int = 50,
    damping: bool = True,
) -> NonlinearResult:
    """Resuelve f(x)=0 mediante Newton, con retroceso opcional."""
    x = float(x0)
    f_initial = abs(float(function(x)))
    residuals = [f_initial]
    steps: list[float] = []
    dampings: list[float] = []
    target = atol + rtol * f_initial
    for k in range(1, maxiter + 1):
        fx = float(function(x))
        dfx = float(derivative(x))
        if not np.isfinite(dfx) or abs(dfx) <= np.finfo(float).eps:
            return NonlinearResult(np.array([x]), False, k - 1, residuals, steps, dampings,
                                   "Derivada nula o no finita")
        step = -fx / dfx
        alpha = 1.0
        if damping:
            current = abs(fx)
            while alpha > 2.0**-20 and abs(float(function(x + alpha * step))) > (1.0 - 1.0e-4 * alpha) * current:
                alpha *= 0.5
        x_new = x + alpha * step
        residual = abs(float(function(x_new)))
        residuals.append(residual)
        steps.append(abs(alpha * step))
        dampings.append(alpha)
        if residual <= target and abs(alpha * step) <= xtol * (1.0 + abs(x_new)):
            return NonlinearResult(np.array([x_new]), True, k, residuals, steps, dampings,
                                   "Convergencia por residuo e incremento")
        x = x_new
    return NonlinearResult(np.array([x]), False, maxiter, residuals, steps, dampings,
                           "Número máximo de iteraciones alcanzado")


def newton_system(
    residual: Callable[[Array], Array],
    x0: Array,
    jacobian: Callable[[Array], Array] | None = None,
    *,
    atol: float = 1.0e-10,
    rtol: float = 1.0e-8,
    xtol: float = 1.0e-10,
    maxiter: int = 40,
    line_search: bool = True,
) -> NonlinearResult:
    """Resuelve F(x)=0 con Newton amortiguado y búsqueda de Armijo."""
    x = np.asarray(x0, dtype=float).copy()
    f = np.asarray(residual(x), dtype=float)
    f0 = _norm(f)
    target = atol + rtol * f0
    residuals = [f0]
    steps: list[float] = []
    dampings: list[float] = []
    if f0 <= target:
        return NonlinearResult(x, True, 0, residuals, steps, dampings, "La aproximación inicial ya satisface la tolerancia")

    for k in range(1, maxiter + 1):
        jac = finite_difference_jacobian(residual, x) if jacobian is None else jacobian(x)
        try:
            delta = spsolve(jac.tocsr(), -f) if sparse.issparse(jac) else np.linalg.solve(np.asarray(jac, float), -f)
        except Exception as exc:
            return NonlinearResult(x, False, k - 1, residuals, steps, dampings,
                                   f"Fallo en el sistema lineal de Newton: {exc}")

        alpha = 1.0
        phi = 0.5 * _norm(f) ** 2
        if line_search:
            while alpha > 2.0**-20:
                trial_f = np.asarray(residual(x + alpha * delta), dtype=float)
                if 0.5 * _norm(trial_f) ** 2 <= (1.0 - 1.0e-4 * alpha) * phi:
                    break
                alpha *= 0.5
        x = x + alpha * delta
        f = np.asarray(residual(x), dtype=float)
        rn = _norm(f)
        sn = _norm(alpha * delta)
        residuals.append(rn)
        steps.append(sn)
        dampings.append(alpha)
        if rn <= target and sn <= xtol * (1.0 + _norm(x)):
            return NonlinearResult(x, True, k, residuals, steps, dampings,
                                   "Convergencia por residuo e incremento")
        if alpha <= 2.0**-20:
            return NonlinearResult(x, False, k, residuals, steps, dampings,
                                   "La búsqueda lineal no encontró un paso aceptable")
    return NonlinearResult(x, False, maxiter, residuals, steps, dampings,
                           "Número máximo de iteraciones alcanzado")
