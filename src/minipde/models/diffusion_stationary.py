"""Difusión estacionaria 1D con conductividad variable.

    -(k(x) u')' = q(x),  0 < x < L,   u(0) = u0,   -k(L) u'(L) = h [u(L) - u_inf]

Discretización conservativa por volúmenes de control; las ecuaciones de cada
fila están en docs/actividad1_discretizacion.md. Todas las filas se escriben
en forma de flujo (W/m^2); la de Dirichlet se escala por w_{1/2}.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import sparse
from scipy.sparse.linalg import spsolve

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.linear_solvers import thomas
from minipde.mesh import uniform_grid, uniform_spacing

Field = Callable[[np.ndarray], np.ndarray]

INTERFACE_METHODS = ("midpoint", "arithmetic", "harmonic", "harmonic_integral")
# Elección por defecto justificada en docs/actividad1_alineacion.md: exacta con
# interfaces en nodos, orden 2 con interfaces dentro de celdas (si se declaran
# breakpoints) y orden 2 con k suave.
DEFAULT_INTERFACE = "harmonic_integral"
SOLVERS = ("thomas", "scipy")

# Cuadratura de Gauss-Legendre en [-1, 1] para integrar la fuente en cada
# semicelda (exacta para polinomios de grado <= 7).
_GAUSS_X, _GAUSS_W = leggauss(4)


# ---------------------------------------------------------------------------
# Definición del modelo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StationaryDiffusionProblem:
    """Datos del problema: dominio, coeficientes y condiciones de contorno.

    ``conductivity`` y ``source`` son funciones vectorizadas de x. La
    positividad de k se comprueba al ensamblar, sobre los puntos usados.

    ``breakpoints`` (opcional) son las posiciones interiores donde k o q son
    discontinuas (interfaces entre materiales). Las integrales de 1/k y de q
    se parten en esos puntos, de modo que se calculan exactamente aunque la
    interfaz caiga dentro de una celda.
    """

    length: float
    conductivity: Field
    source: Field
    left: DirichletBC
    right: RobinBC
    breakpoints: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not math.isfinite(self.length) or self.length <= 0.0:
            raise ValueError(f"length must be finite and positive, got {self.length!r}")
        if not callable(self.conductivity) or not callable(self.source):
            raise TypeError("conductivity and source must be callables of x")
        if not isinstance(self.left, DirichletBC):
            raise TypeError("left boundary must be a DirichletBC")
        if not isinstance(self.right, RobinBC):
            raise TypeError("right boundary must be a RobinBC")
        bp = tuple(float(c) for c in self.breakpoints)
        if any(not (0.0 < c < self.length) for c in bp) or any(
            b <= a for a, b in itertools.pairwise(bp)
        ):
            raise ValueError("breakpoints must be strictly increasing and inside (0, length)")
        object.__setattr__(self, "breakpoints", bp)


@dataclass
class TridiagonalSystem:
    """Sistema A u = rhs con A tridiagonal.

    lower[i-1] = A[i, i-1],  diag[i] = A[i, i],  upper[i] = A[i, i+1].
    ``conductance`` (w_{i+1/2}, N-1) y ``source`` (Q_i, N) son los coeficientes
    con los que se ensambló; se guardan para el post-proceso (flujos, balance).
    """

    lower: np.ndarray
    diag: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray
    conductance: np.ndarray | None = None
    source: np.ndarray | None = None

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Producto A v sin formar la matriz."""
        v = np.asarray(v, dtype=float)
        out = self.diag * v
        out[:-1] += self.upper * v[1:]
        out[1:] += self.lower * v[:-1]
        return out

    def to_sparse(self) -> sparse.csr_matrix:
        """Matriz A en formato CSR."""
        return sparse.diags([self.lower, self.diag, self.upper], [-1, 0, 1], format="csr")


@dataclass
class DiffusionSolution:
    """Solución discreta junto con el sistema que la produjo."""

    problem: StationaryDiffusionProblem
    x: np.ndarray
    u: np.ndarray
    system: TridiagonalSystem
    interface: str


# ---------------------------------------------------------------------------
# Discretización
# ---------------------------------------------------------------------------


def _evaluate(f: Field, x: np.ndarray, name: str) -> np.ndarray:
    """Evalúa un campo y lo devuelve con la forma de x (admite constantes)."""
    values = np.broadcast_to(np.asarray(f(x), dtype=float), x.shape).copy()
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be finite")
    return values


def _spacing(x: np.ndarray) -> float:
    """Valida una malla uniforme con al menos 3 nodos y devuelve dx = L/(N-1)."""
    return uniform_spacing(x, min_nodes=3)


def face_conductivity(
    x: np.ndarray,
    k: Field,
    method: str = DEFAULT_INTERFACE,
    breakpoints: tuple[float, ...] = (),
) -> np.ndarray:
    """Conductividad en las caras x_{i+1/2} (vector de tamaño N-1).

    midpoint:          k(x_{i+1/2})                    (exacta si las interfaces están en nodos)
    arithmetic:        (k_i + k_{i+1}) / 2
    harmonic:          2 k_i k_{i+1} / (k_i + k_{i+1})
    harmonic_integral: dx / ∫_{x_i}^{x_{i+1}} dx/k     (resistencia térmica en serie; la
                       integral se parte en ``breakpoints`` y es exacta para k por tramos)
    """
    if method not in INTERFACE_METHODS:
        raise ValueError(f"unknown interface method {method!r}; use one of {INTERFACE_METHODS}")
    x = np.asarray(x, dtype=float)

    if method == "midpoint":
        k_face = _evaluate(k, 0.5 * (x[:-1] + x[1:]), "conductivity")
    elif method == "harmonic_integral":
        def inv_k(s):
            ks = _evaluate(k, s, "conductivity")
            if np.any(ks <= 0.0):
                raise ValueError("conductivity must be positive")
            return 1.0 / ks

        resistance = _integrate(inv_k, x[:-1], x[1:], breakpoints)
        k_face = (x[1:] - x[:-1]) / resistance
    else:
        k_node = _evaluate(k, x, "conductivity")
        if np.any(k_node <= 0.0):
            raise ValueError("conductivity must be positive")
        k_left, k_right = k_node[:-1], k_node[1:]
        if method == "arithmetic":
            k_face = 0.5 * (k_left + k_right)
        else:
            k_face = 2.0 * k_left * k_right / (k_left + k_right)

    if np.any(k_face <= 0.0):
        raise ValueError("conductivity must be positive")
    return k_face


def _gauss(f: Field, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Integral de f en cada intervalo [a_j, b_j] con Gauss-Legendre de 4 puntos."""
    mid = 0.5 * (a + b)[:, None]
    half = 0.5 * (b - a)[:, None]
    values = _evaluate(f, mid + half * _GAUSS_X, "integrand")
    return np.sum(half * _GAUSS_W * values, axis=1)


def _integrate(
    f: Field, a: np.ndarray, b: np.ndarray, breakpoints: tuple[float, ...] = ()
) -> np.ndarray:
    """Integral de f en cada [a_j, b_j], partiendo en los ``breakpoints`` interiores.

    Gauss es exacto para polinomios de grado <= 7 en cada tramo, así que una
    función polinómica por tramos con saltos en los breakpoints se integra
    exactamente. Solo se recalculan los (pocos) intervalos que contienen uno.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    result = _gauss(f, a, b)
    if not breakpoints:
        return result
    # Los intervalos están ordenados (a creciente): cada breakpoint solo puede
    # caer en el intervalo que localiza searchsorted. Coste extra O(nº de cortes).
    cuts = np.asarray(breakpoints, dtype=float)
    j = np.searchsorted(a, cuts, side="right") - 1
    inside = (j >= 0) & (cuts > a[np.maximum(j, 0)]) & (cuts < b[np.maximum(j, 0)])
    for jj in np.unique(j[inside]):
        nodes = np.concatenate(([a[jj]], cuts[inside & (j == jj)], [b[jj]]))
        result[jj] = _gauss(f, nodes[:-1], nodes[1:]).sum()
    return result


def integrate_source(
    x: np.ndarray, q: Field, breakpoints: tuple[float, ...] = ()
) -> np.ndarray:
    """Q_i = integral de q sobre el volumen de control V_i (vector de tamaño N).

    Cada V_i se parte en [x_{i-1/2}, x_i] y [x_i, x_{i+1/2}], y además en los
    ``breakpoints``: una discontinuidad de q en un nodo o en un breakpoint
    declarado se integra exactamente.
    """
    x = np.asarray(x, dtype=float)
    dx = _spacing(x)
    Q = np.zeros_like(x)
    Q[1:] += _integrate(q, x[1:] - 0.5 * dx, x[1:], breakpoints)  # semicelda izquierda
    Q[:-1] += _integrate(q, x[:-1], x[:-1] + 0.5 * dx, breakpoints)  # semicelda derecha
    return Q


def assemble_diffusion_1d(
    problem: StationaryDiffusionProblem,
    x: np.ndarray,
    interface: str = DEFAULT_INTERFACE,
) -> TridiagonalSystem:
    """Ensambla el sistema tridiagonal en forma de flujo (W/m^2 por fila).

    Fila 0     : w_{1/2} u_0 = w_{1/2} u0
    Fila i     : -w_{i-1/2} u_{i-1} + (w_{i-1/2} + w_{i+1/2}) u_i - w_{i+1/2} u_{i+1} = Q_i
    Fila M=N-1 : -w_{M-1/2} u_{M-1} + (w_{M-1/2} + h) u_M = h u_inf + Q_M
    con w_{i+1/2} = k_{i+1/2} / dx.
    """
    x = np.asarray(x, dtype=float)
    dx = _spacing(x)
    L = problem.length
    if not (math.isclose(x[0], 0.0, abs_tol=1e-12 * L) and math.isclose(x[-1], L, rel_tol=1e-12)):
        raise ValueError(f"grid must span [0, {L}]")

    bp = problem.breakpoints
    w = face_conductivity(x, problem.conductivity, interface, bp) / dx
    Q = integrate_source(x, problem.source, bp)
    return assemble_tridiagonal(w, Q, problem.left, problem.right)


def assemble_tridiagonal(
    w: np.ndarray, Q: np.ndarray, left: DirichletBC, right: RobinBC
) -> TridiagonalSystem:
    """Ensambla las filas a partir de conductancias w_{i+1/2} (N-1) y fuentes Q_i (N).

    Separa el ensamblaje (estructura de filas y condiciones de contorno) del
    cálculo de los coeficientes, de modo que distintas estrategias para k y q
    comparten exactamente las mismas ecuaciones.
    """
    w, Q = np.asarray(w, dtype=float), np.asarray(Q, dtype=float)
    if w.ndim != 1 or Q.shape != (w.size + 1,) or w.size < 2:
        raise ValueError("expected w of size N-1 and Q of size N, with N >= 3")
    if np.any(w <= 0.0) or not np.all(np.isfinite(w)) or not np.all(np.isfinite(Q)):
        raise ValueError("conductances must be finite and positive and sources finite")
    h, u_inf = right.h, right.u_inf

    n = Q.size
    lower = np.zeros(n - 1)
    diag = np.zeros(n)
    upper = np.zeros(n - 1)
    rhs = Q.copy()

    # Dirichlet en x = 0 (fila escalada por w_{1/2}).
    diag[0] = w[0]
    rhs[0] = w[0] * left.value

    # Nodos interiores: balance de flujos en V_i.
    lower[:-1] = -w[:-1]
    diag[1:-1] = w[:-1] + w[1:]
    upper[1:] = -w[1:]

    # Robin en x = L: balance en la media celda V_M.
    lower[-1] = -w[-1]
    diag[-1] = w[-1] + h
    rhs[-1] = h * u_inf + Q[-1]

    return TridiagonalSystem(lower, diag, upper, rhs, conductance=w.copy(), source=Q.copy())


# ---------------------------------------------------------------------------
# Resolución
# ---------------------------------------------------------------------------


def solve_diffusion_1d(
    problem: StationaryDiffusionProblem,
    n: int,
    interface: str = DEFAULT_INTERFACE,
    solver: str = "thomas",
) -> DiffusionSolution:
    """Resuelve en una malla uniforme de ``n`` nodos.

    solver = "thomas": algoritmo de Thomas de MiniPDE sobre las diagonales.
    solver = "scipy":  scipy.sparse.linalg.spsolve (referencia).
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; use one of {SOLVERS}")
    x = uniform_grid(0.0, problem.length, n)
    system = assemble_diffusion_1d(problem, x, interface)

    if solver == "thomas":
        u = thomas(system.lower, system.diag, system.upper, system.rhs)
    else:
        u = spsolve(system.to_sparse(), system.rhs)

    return DiffusionSolution(problem, x, np.asarray(u, dtype=float), system, interface)


# ---------------------------------------------------------------------------
# Post-proceso y verificación
# ---------------------------------------------------------------------------


def _face_fluxes_data(solution: DiffusionSolution) -> tuple[np.ndarray, np.ndarray]:
    """w y Q con los que se ensambló el sistema (coherentes con la solución)."""
    s = solution.system
    if s.conductance is not None and s.source is not None:
        return s.conductance, s.source
    x, p = solution.x, solution.problem
    w = face_conductivity(x, p.conductivity, solution.interface, p.breakpoints) / _spacing(x)
    return w, integrate_source(x, p.source, p.breakpoints)


def boundary_fluxes(solution: DiffusionSolution) -> tuple[float, float]:
    """Flujos phi = -k u' (positivos en +x) en x=0 y x=L.

    phi_0 = -w_{1/2} (u_1 - u_0) - Q_0     (balance en la media celda V_0)
    phi_L = h (u_M - u_inf)                (condición Robin)
    """
    u, right = solution.u, solution.problem.right
    w, Q = _face_fluxes_data(solution)
    phi_0 = -w[0] * (u[1] - u[0]) - Q[0]
    phi_L = right.h * (u[-1] - right.u_inf)
    return float(phi_0), float(phi_L)


def balance_defect(solution: DiffusionSolution) -> float:
    """Defecto relativo del balance global discreto.

    |h (u_M - u_inf) - phi_{1/2} - sum_{i>=1} Q_i| / sum_i |Q_i|
    Si no hay fuente, se normaliza con |phi_L|.
    """
    u, right = solution.u, solution.problem.right
    w, Q = _face_fluxes_data(solution)
    phi_L = right.h * (u[-1] - right.u_inf)
    phi_half = -w[0] * (u[1] - u[0])
    defect = abs(phi_L - phi_half - Q[1:].sum())
    scale = np.abs(Q).sum() or abs(phi_L) or 1.0
    return float(defect / scale)
