"""Difusión estacionaria 1D con conductividad variable.

    -(k(x) u')' = q(x),  0 < x < L,   u(0) = u0,   -k(L) u'(L) = h [u(L) - u_inf]

Discretización conservativa por volúmenes de control; las ecuaciones de cada
fila están en docs/actividad1_discretizacion.md. Todas las filas se escriben
en forma de flujo (W/m^2); la de Dirichlet se escala por w_{1/2}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import sparse

from minipde.boundary_conditions import DirichletBC, RobinBC

Field = Callable[[np.ndarray], np.ndarray]

INTERFACE_METHODS = ("midpoint", "arithmetic", "harmonic")
SOLVERS = ("thomas", "scipy")


# ---------------------------------------------------------------------------
# Definición del modelo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StationaryDiffusionProblem:
    """Datos del problema.

    Validación esperada:
      - ``length`` finito y > 0 (ValueError);
      - ``left`` es DirichletBC y ``right`` es RobinBC (TypeError);
      - ``conductivity`` y ``source`` invocables (TypeError).
    La positividad de k se comprueba al ensamblar, sobre los puntos usados.
    """

    length: float
    conductivity: Field
    source: Field
    left: DirichletBC
    right: RobinBC

    def __post_init__(self) -> None:
        raise NotImplementedError("validación pendiente")


@dataclass
class TridiagonalSystem:
    """Sistema A u = rhs con A tridiagonal.

    lower[i-1] = A[i, i-1],  diag[i] = A[i, i],  upper[i] = A[i, i+1].
    """

    lower: np.ndarray
    diag: np.ndarray
    upper: np.ndarray
    rhs: np.ndarray

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Producto A v sin formar la matriz."""
        raise NotImplementedError

    def to_sparse(self) -> sparse.csr_matrix:
        """Matriz A en formato CSR (scipy.sparse.diags)."""
        raise NotImplementedError


@dataclass
class DiffusionSolution:
    problem: StationaryDiffusionProblem
    x: np.ndarray
    u: np.ndarray
    system: TridiagonalSystem
    interface: str


# ---------------------------------------------------------------------------
# Discretización
# ---------------------------------------------------------------------------


def face_conductivity(x: np.ndarray, k: Field, method: str = "midpoint") -> np.ndarray:
    """k en las caras x_{i+1/2}; devuelve un vector de tamaño N-1.

    midpoint:   k(x_{i+1/2})
    arithmetic: (k_i + k_{i+1}) / 2
    harmonic:   2 k_i k_{i+1} / (k_i + k_{i+1})
    ValueError si ``method`` no es uno de INTERFACE_METHODS o si k <= 0.
    """
    raise NotImplementedError


def integrate_source(x: np.ndarray, q: Field) -> np.ndarray:
    """Q_i = integral de q sobre el volumen de control V_i (tamaño N).

    Cada V_i se parte en sus dos mitades [x_{i-1/2}, x_i] y [x_i, x_{i+1/2}]
    y se integra cada una con Gauss-Legendre, de modo que una discontinuidad
    de q situada en un nodo se integra exactamente.
    """
    raise NotImplementedError


def assemble_diffusion_1d(
    problem: StationaryDiffusionProblem,
    x: np.ndarray,
    interface: str = "midpoint",
) -> TridiagonalSystem:
    """Ensambla el sistema tridiagonal en forma de flujo.

    Fila 0     : w_{1/2} u_0 = w_{1/2} u0
    Fila i     : -w_{i-1/2} u_{i-1} + (w_{i-1/2} + w_{i+1/2}) u_i - w_{i+1/2} u_{i+1} = Q_i
    Fila M=N-1 : -w_{M-1/2} u_{M-1} + (w_{M-1/2} + h) u_M = h u_inf + Q_M
    con w_{i+1/2} = k_{i+1/2} / dx.

    ValueError si la malla no es uniforme, no cubre [0, L] o tiene menos de 3 nodos.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Resolución
# ---------------------------------------------------------------------------


def solve_diffusion_1d(
    problem: StationaryDiffusionProblem,
    n: int,
    interface: str = "midpoint",
    solver: str = "thomas",
) -> DiffusionSolution:
    """Resuelve en una malla uniforme de ``n`` nodos.

    solver = "thomas" usa minipde.linear_solvers.thomas sobre las diagonales;
    solver = "scipy" usa scipy.sparse.linalg.spsolve. ValueError en otro caso.
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------
# Post-proceso y verificación
# ---------------------------------------------------------------------------


def boundary_fluxes(solution: DiffusionSolution) -> tuple[float, float]:
    """Flujos phi = -k u' (positivos en +x) en x=0 y x=L.

    phi_0 = -w_{1/2} (u_1 - u_0) - Q_0     (balance en la media celda V_0)
    phi_L = h (u_M - u_inf)                (condición Robin)
    """
    raise NotImplementedError


def balance_defect(solution: DiffusionSolution) -> float:
    """Defecto relativo del balance global discreto.

    |h (u_M - u_inf) - phi_{1/2} - sum_{i>=1} Q_i| / sum_i |Q_i|
    (si no hay fuente, se normaliza con |phi_L|).
    """
    raise NotImplementedError
