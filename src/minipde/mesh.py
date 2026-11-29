"""One-dimensional mesh utilities."""
import numpy as np

# Tolerancia de uniformidad relativa a la longitud del dominio. np.linspace
# comete errores de redondeo ~ eps·|x| en cada nodo, es decir ~ eps·N relativos
# al paso: con una tolerancia relativa al paso (p. ej. 1e-10) una malla fina en
# un dominio pequeño (L = 2 mm, N = 10^6) se rechazaría por error.
UNIFORM_ATOL_REL = 1e-12


def uniform_grid(a: float, b: float, n: int) -> np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise TypeError("n must be an integer")
    if n < 2 or not np.isfinite(a) or not np.isfinite(b) or b <= a:
        raise ValueError("require finite a < b and n >= 2")
    return np.linspace(a, b, n, dtype=float)


def uniform_spacing(x: np.ndarray, min_nodes: int = 2) -> float:
    """Valida una malla 1D uniforme y creciente y devuelve su paso.

    El paso se calcula como (x[-1] - x[0]) / (N - 1), no como x[1] - x[0], para
    no heredar el error de redondeo de un único intervalo. La uniformidad se
    comprueba con una tolerancia absoluta UNIFORM_ATOL_REL · (x[-1] - x[0]).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < min_nodes:
        raise ValueError(f"a one-dimensional grid with at least {min_nodes} nodes is required")
    if not np.all(np.isfinite(x)):
        raise ValueError("grid must be finite")
    dx = np.diff(x)
    if np.any(dx <= 0.0):
        raise ValueError("grid must be strictly increasing")
    length = x[-1] - x[0]
    h = length / (x.size - 1)
    if np.max(np.abs(dx - h)) > UNIFORM_ATOL_REL * length:
        raise ValueError("a uniform grid is required")
    return float(h)
