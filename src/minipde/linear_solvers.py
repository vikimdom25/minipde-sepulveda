"""Solvers lineales de MiniPDE: directos (NumPy/SciPy), Thomas, Jacobi y Gauss-Seidel."""

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from minipde.verification import relative_residual

METHODS = ("auto", "dense_direct", "sparse_direct", "thomas", "jacobi", "gauss_seidel")


@dataclass
class SolverResult:
    """Resultado común de ``solve_linear_system``.

    ``residual_history`` contiene el residuo relativo ||b - A x|| / ||b|| tras
    cada iteración (una sola entrada en los métodos directos).
    """

    x: np.ndarray
    converged: bool
    iterations: int
    residual_history: list[float]
    elapsed: float
    method: str


def thomas(lower, diag, upper, b):
    """Resuelve un sistema tridiagonal A x = b con el algoritmo de Thomas.

    Parámetros
    ----------
    lower : (n-1,)  subdiagonal,      lower[i-1] = A[i, i-1]
    diag  : (n,)    diagonal,         diag[i]    = A[i, i]
    upper : (n-1,)  superdiagonal,    upper[i]   = A[i, i+1]
    b     : (n,)    lado derecho

    Coste O(n). Es eliminación gaussiana sin pivoteo: estable si A es
    diagonalmente dominante o simétrica definida positiva (caso de las
    discretizaciones de difusión de MiniPDE). Lanza ValueError si los tamaños
    no son coherentes o hay valores no finitos, y LinAlgError si aparece un
    pivote nulo o no finito (A singular o método inadecuado sin pivoteo).
    """
    a = np.array(lower, dtype=float, copy=True)
    d = np.array(diag, dtype=float, copy=True)
    c = np.array(upper, dtype=float, copy=True)
    q = np.array(b, dtype=float, copy=True)

    if d.ndim != 1 or d.size < 1:
        raise ValueError("diag must be a non-empty 1D array")
    n = d.size
    if a.shape != (n - 1,) or c.shape != (n - 1,) or q.shape != (n,):
        raise ValueError(
            f"inconsistent sizes: lower {a.shape}, diag {d.shape}, upper {c.shape}, b {q.shape}; "
            f"expected ({n - 1},), ({n},), ({n - 1},), ({n},)"
        )
    if not all(np.all(np.isfinite(v)) for v in (a, d, c, q)):
        raise ValueError("tridiagonal system contains non-finite values")

    def check_pivot(i):
        if d[i] == 0.0 or not np.isfinite(d[i]):
            raise np.linalg.LinAlgError(f"zero or non-finite pivot at row {i}")

    # Eliminación hacia delante.
    for i in range(1, n):
        check_pivot(i - 1)
        m = a[i - 1] / d[i - 1]
        d[i] -= m * c[i - 1]
        q[i] -= m * q[i - 1]
    check_pivot(n - 1)

    # Sustitución hacia atrás.
    x = np.empty(n)
    x[-1] = q[-1] / d[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (q[i] - c[i] * x[i + 1]) / d[i]
    return x


def _jacobi_step(M, x, b, diag):
    """x_{k+1} = x_k + D^{-1} (b - M x_k)."""
    return x + (b - M @ x) / diag


def _gauss_seidel_step(M, x, b, diag):
    """Un barrido de Gauss-Seidel (actualización en el sitio, filas en orden).

    Con M en CSR se recorren solo los elementos no nulos de cada fila: coste
    O(nnz) por barrido. Al actualizar x en el sitio, las componentes j < i ya
    son las nuevas y las j > i las antiguas, como exige el método.
    """
    x = x.copy()
    if sparse.issparse(M):
        indptr, indices, data = M.indptr, M.indices, M.data
        for i in range(x.size):
            cols = indices[indptr[i]:indptr[i + 1]]
            vals = data[indptr[i]:indptr[i + 1]]
            off = cols != i
            x[i] = (b[i] - vals[off] @ x[cols[off]]) / diag[i]
    else:
        for i in range(x.size):
            row = M[i]
            x[i] = (b[i] - row[:i] @ x[:i] - row[i + 1:] @ x[i + 1:]) / diag[i]
    return x


def solve_linear_system(A, b, method="auto", tol=1e-10, maxiter=10000, x0=None):
    """Interfaz común para resolver A x = b.

    method:
        "auto"           sparse_direct si A es dispersa, dense_direct si no
        "dense_direct"   numpy.linalg.solve
        "sparse_direct"  scipy.sparse.linalg.spsolve
        "thomas"         algoritmo de Thomas (A tridiagonal; extrae sus diagonales)
        "jacobi"         iterativo; criterio: residuo relativo <= tol
        "gauss_seidel"   iterativo; criterio: residuo relativo <= tol
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    b = np.asarray(b, float)
    if method == "auto":
        method = "sparse_direct" if sparse.issparse(A) else "dense_direct"

    t0 = time.perf_counter()
    if method == "dense_direct":
        x = np.linalg.solve(np.asarray(A), b)
    elif method == "sparse_direct":
        x = spsolve(A, b)
    elif method == "thomas":
        if sparse.issparse(A):  # extrae las diagonales sin formar la matriz densa
            x = thomas(A.diagonal(-1), A.diagonal(0), A.diagonal(1), b)
        else:
            D = np.asarray(A)
            x = thomas(np.diag(D, -1), np.diag(D), np.diag(D, 1), b)

    if method in ("dense_direct", "sparse_direct", "thomas"):
        history = [relative_residual(A, x, b)]
        return SolverResult(np.asarray(x), True, 1, history,
                            time.perf_counter() - t0, method)

    # Métodos iterativos.
    M = A.tocsr() if sparse.issparse(A) else np.asarray(A)
    diag = M.diagonal() if sparse.issparse(M) else np.diag(M)
    if np.any(diag == 0):
        raise ValueError("zero on diagonal")
    step = _jacobi_step if method == "jacobi" else _gauss_seidel_step
    x = np.zeros(b.size) if x0 is None else np.array(x0, float, copy=True)
    history, converged, k = [], False, 0
    for k in range(1, maxiter + 1):
        x = step(M, x, b, diag)
        history.append(relative_residual(M, x, b))
        if history[-1] <= tol:
            converged = True
            break
    return SolverResult(x, converged, k, history, time.perf_counter() - t0, method)
