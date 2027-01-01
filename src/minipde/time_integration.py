"""Integradores temporales de un paso y sus funciones de estabilidad.

Métodos: Euler explícito, Euler implícito, Heun (RK2) y Runge-Kutta clásico
(RK4), programados desde cero (sin ``scipy.integrate``).

Convenio: un *paso* es un objeto invocable ``step(t, y, dt) -> y_siguiente``.

    explicit_euler(f), heun(f), rk4(f)   para y' = f(t, y)
    implicit_euler_scalar(lam)           para y' = lam·y
    ImplicitEulerSystem(A)               para U' = A·U (resuelve un sistema por paso)

``integrate`` aplica cualquiera de ellos N veces. La deducción de cada R(z)
está en docs/actividad2_deducciones.md.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

# ---------------------------------------------------------------------------
# Funciones de estabilidad: y_{n+1} = R(z) y_n para y' = λy, con z = λΔt
# ---------------------------------------------------------------------------


def stability_explicit_euler(z):
    """R(z) = 1 + z."""
    return 1.0 + np.asarray(z)[()]


def stability_implicit_euler(z):
    """R(z) = 1 / (1 - z), con un polo simple en z = 1.

    En el polo se devuelve ``inf``: el método no está definido allí, y así
    |R| <= 1 resulta falso sin producir ``nan`` ni avisos de división.
    """
    den = np.asarray(1.0 - np.asarray(z))
    out = np.full(den.shape, np.inf, dtype=den.dtype)
    np.divide(1.0, den, out=out, where=den != 0)
    return out[()]


def stability_heun(z):
    """R(z) = 1 + z + z²/2."""
    z = np.asarray(z)[()]
    return 1.0 + z * (1.0 + z / 2.0)


def stability_rk4(z):
    """R(z) = 1 + z + z²/2 + z³/6 + z⁴/24 (en forma de Horner)."""
    z = np.asarray(z)[()]
    return 1.0 + z * (1.0 + z / 2.0 * (1.0 + z / 3.0 * (1.0 + z / 4.0)))


STABILITY_FUNCTIONS = {
    "euler_explicito": stability_explicit_euler,
    "euler_implicito": stability_implicit_euler,
    "heun": stability_heun,
    "rk4": stability_rk4,
}


# ---------------------------------------------------------------------------
# Número de pasos
# ---------------------------------------------------------------------------


def check_time_step(dt):
    """Lanza ValueError si Δt no es un número finito y positivo."""
    if not (math.isfinite(dt) and dt > 0.0):
        raise ValueError(f"time step must be positive and finite, got {dt}")


def step_count(t_final, dt_nominal):
    """N = ceil(T / Δt_nom) y paso efectivo Δt = T / N, que llega a T exactamente.

    Si T/Δt_nom es entero salvo redondeo se usa ese entero. Sin esta precaución
    un cociente como 40,00000000000001 daría 41 pasos en lugar de 40.
    """
    check_time_step(t_final)
    check_time_step(dt_nominal)
    ratio = t_final / dt_nominal
    nearest = round(ratio)
    is_integer = nearest >= 1 and math.isclose(ratio, nearest, rel_tol=1e-12)
    n = nearest if is_integer else math.ceil(ratio)
    return n, t_final / n


# ---------------------------------------------------------------------------
# Un paso de cada método
# ---------------------------------------------------------------------------


def explicit_euler(f):
    """y_{n+1} = y_n + Δt f(t_n, y_n). Orden 1, una evaluación de f por paso."""

    def step(t, y, dt):
        check_time_step(dt)
        return y + dt * f(t, y)

    return step


def heun(f):
    """Heun (RK2, trapecio explícito). Orden 2, dos evaluaciones de f por paso."""

    def step(t, y, dt):
        check_time_step(dt)
        k1 = f(t, y)
        k2 = f(t + dt, y + dt * k1)
        return y + 0.5 * dt * (k1 + k2)

    return step


def rk4(f):
    """Runge-Kutta clásico. Orden 4, cuatro evaluaciones de f por paso."""

    def step(t, y, dt):
        check_time_step(dt)
        half = 0.5 * dt
        k1 = f(t, y)
        k2 = f(t + half, y + half * k1)
        k3 = f(t + half, y + half * k2)
        k4 = f(t + dt, y + dt * k3)
        return y + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    return step


def implicit_euler_scalar(lam):
    """Euler implícito para y' = λy: (1 - λΔt) y_{n+1} = y_n.

    Si λΔt = 1 la ecuación del paso es 0·y_{n+1} = y_n, sin solución para
    y_n != 0: se lanza LinAlgError.
    """

    def step(t, y, dt):
        check_time_step(dt)
        den = 1.0 - dt * lam
        if den == 0.0:
            raise np.linalg.LinAlgError("implicit Euler is singular: lambda*dt = 1")
        return y / den

    return step


class ImplicitEulerSystem:
    """Euler implícito para U' = A U: resuelve (I - Δt A) U^{n+1} = U^n.

    Nunca se forma la inversa. Como la matriz no cambia mientras Δt sea
    constante, se factoriza una sola vez (LU dispersa) y en cada paso solo se
    hacen las dos sustituciones triangulares.

    ``solve`` permite cambiar el solver lineal: una función
    ``solve(matriz, rhs, estimacion_inicial) -> x``. Se usa para estudiar el
    efecto de un residuo algebraico no despreciable.
    """

    def __init__(self, A, solve=None):
        self.A = sparse.csc_array(A)
        if self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be square")
        self._solve = solve
        self._dt = None
        self.matrix = None
        self._lu = None

    def _prepare(self, dt):
        self.matrix = sparse.csc_array(sparse.identity(self.A.shape[0]) - dt * self.A)
        if self._solve is None:
            try:
                self._lu = splu(self.matrix)
            except RuntimeError as exc:  # SuperLU: "Factor is exactly singular"
                raise np.linalg.LinAlgError("I - dt*A is singular") from exc
        self._dt = dt

    def __call__(self, t, y, dt):
        check_time_step(dt)
        if dt != self._dt:
            self._prepare(dt)
        if self._solve is None:
            return self._lu.solve(y)
        return self._solve(self.matrix, y, y)

    def relative_residuals(self, Y):
        """||U^n - (I - Δt A) U^{n+1}||_2 / ||U^n||_2 en cada paso de la trayectoria Y."""
        if self.matrix is None:
            raise RuntimeError("no step has been taken yet")
        residual = Y[:-1].T - self.matrix @ Y[1:].T
        return np.linalg.norm(residual, axis=0) / np.linalg.norm(Y[:-1], axis=1)


# ---------------------------------------------------------------------------
# Bucle temporal
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Trajectory:
    """Solución en todos los instantes: ``y[n]`` aproxima y(t[n])."""

    t: np.ndarray
    y: np.ndarray
    dt: float

    @property
    def final(self):
        return self.y[-1]


def integrate(step, y0, t_final, n_steps):
    """Aplica ``step`` ``n_steps`` veces desde t = 0 hasta t = ``t_final``."""
    if isinstance(n_steps, bool) or not isinstance(n_steps, (int, np.integer)):
        raise TypeError("n_steps must be an integer")
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1")
    check_time_step(t_final)
    dt = t_final / n_steps
    t = np.linspace(0.0, t_final, n_steps + 1)
    y0 = np.asarray(y0)
    y = np.empty((n_steps + 1, *y0.shape), dtype=np.result_type(y0, float))
    y[0] = y0
    for n in range(n_steps):
        y[n + 1] = step(t[n], y[n], dt)
    return Trajectory(t, y, dt)
