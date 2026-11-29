import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


@dataclass
class SolverResult:
    x: np.ndarray
    converged: bool
    iterations: int
    residual_history: list[float]
    elapsed: float
    method: str

def _relres(A,x,b):
    r=b-A@x; d=np.linalg.norm(b)
    return float(np.linalg.norm(r)/(d if d else 1.0))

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

def solve_linear_system(A,b,method='auto',tol=1e-10,maxiter=10000,x0=None):
    b=np.asarray(b,float); n=b.size
    if method=='auto': method='sparse_direct' if sparse.issparse(A) else 'dense_direct'
    t=time.perf_counter(); hist=[]
    if method=='dense_direct':
        x=np.linalg.solve(np.asarray(A),b); hist=[_relres(A,x,b)]; ok=True; it=1
    elif method=='sparse_direct':
        x=spsolve(A,b); hist=[_relres(A,x,b)]; ok=True; it=1
    elif method in {'jacobi','gauss_seidel'}:
        M=A.tocsr() if sparse.issparse(A) else np.asarray(A)
        x=np.zeros(n) if x0 is None else np.array(x0,float,copy=True)
        diag=M.diagonal() if sparse.issparse(M) else np.diag(M)
        if np.any(diag==0): raise ValueError('zero on diagonal')
        ok=False
        for k in range(1,maxiter+1):
            if method=='jacobi':
                r=b-M@x; xnew=x+r/diag
            else:
                xnew=x.copy()
                for i in range(n):
                    row=M.getrow(i).toarray().ravel() if sparse.issparse(M) else M[i]
                    xnew[i]=(b[i]-row[:i]@xnew[:i]-row[i+1:]@x[i+1:])/diag[i]
            x=xnew; hist.append(_relres(M,x,b))
            if hist[-1] <= tol: ok=True; break
        it=k
    elif method=='thomas':
        if sparse.issparse(A):  # extrae las diagonales sin formar la matriz densa
            x = thomas(A.diagonal(-1), A.diagonal(0), A.diagonal(1), b)
        else:
            D = np.asarray(A)
            x = thomas(np.diag(D, -1), np.diag(D), np.diag(D, 1), b)
        hist=[_relres(A,x,b)]; ok=True; it=1
    else: raise ValueError(f'unknown method: {method}')
    return SolverResult(np.asarray(x),ok,it,hist,time.perf_counter()-t,method)
