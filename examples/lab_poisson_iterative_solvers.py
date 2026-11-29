"""
Experimento: comparacion de solvers para Poisson 1D
   -u''(x) = pi^2 * sin(pi*x),  x in (0,1),  u(0)=u(1)=0
   Solucion exacta: u(x) = sin(pi*x)

Nota sobre Gauss-Seidel:
  La implementacion de referencia usa un bucle Python fila-a-fila,
  lo que la hace O(n) por iteracion en Python puro.  Para n grandes
  esto es muy lento; aqui usamos scipy.linalg.solve_triangular sobre
  la parte triangular inferior de A (equivalente matematico exacto)
  para obtener los mismos resultados en tiempo razonable.
"""

import matplotlib
import numpy as np

matplotlib.use('Agg')
import time

import matplotlib.pyplot as plt
from scipy import linalg

from minipde import assemble_poisson_1d, max_error, solve_linear_system, uniform_grid


def source(x): return np.pi**2 * np.sin(np.pi * x)
def exact(x):  return np.sin(np.pi * x)


def gauss_seidel_fast(A_csr, b, tol=1e-9, maxiter=20000):
    """
    Gauss-Seidel vectorizado: en cada iteracion resuelve
        L x^{k+1} = b - U x^k
    donde L = parte triangular inferior (con diagonal), U = parte estrictamente superior.
    Matematicamente identico al GS escalar; eficiente porque solve_triangular es BLAS.
    """
    n = b.size
    A_dense = A_csr.toarray()
    L = np.tril(A_dense)          # triangular inferior con diagonal
    U = A_dense - L               # parte estrictamente superior
    x = np.zeros(n)
    hist = []
    ok = False
    for k in range(1, maxiter + 1):
        x = linalg.solve_triangular(L, b - U @ x, lower=True)
        r = b - A_csr @ x
        norm_b = np.linalg.norm(b)
        relres = float(np.linalg.norm(r) / (norm_b if norm_b else 1.0))
        hist.append(relres)
        if relres <= tol:
            ok = True
            break
    return x, ok, k, hist


def run_all(n_values):
    methods = ['sparse_direct', 'thomas', 'jacobi', 'gauss_seidel']

    _fig, ax = plt.subplots(figsize=(9, 5))
    results = {}

    for n in n_values:
        x = uniform_grid(0, 1, n)
        A, b = assemble_poisson_1d(x, source, sparse=True)
        u_exact = exact(x)

        print(f"\n{'='*68}")
        print(f"  n = {n}   (h = {1.0/(n-1):.5f})")
        print(f"{'='*68}")
        hdr = f"{'metodo':16s} {'iter':>7s} {'residuo':>12s} {'error_max':>12s} {'tiempo_s':>10s} {'conv':>5s}"
        print(hdr)
        print('-' * 68)

        row = {}
        for m in methods:
            if m == 'gauss_seidel':
                t0 = time.perf_counter()
                xsol, ok, iters, hist = gauss_seidel_fast(A, b, tol=1e-9, maxiter=20000)
                elapsed = time.perf_counter() - t0
                res = hist[-1]
                err = float(np.max(np.abs(xsol - u_exact)))
                conv = "OK" if ok else "NO"
            else:
                r = solve_linear_system(A, b, method=m, tol=1e-9, maxiter=20000)
                xsol  = r.x
                ok    = r.converged
                iters = r.iterations
                hist  = r.residual_history
                res   = hist[-1]
                elapsed = r.elapsed
                err   = max_error(xsol, u_exact)
                conv  = "OK" if ok else "NO"

            print(f"{m:16s} {iters:7d} {res:12.3e} {err:12.3e} {elapsed:10.4f}  {conv}")
            row[m] = {"iters": iters, "residual": res, "error": err, "time": elapsed, "conv": conv}

            if n == 81 and len(hist) > 1:
                ax.semilogy(hist, label=m)

        results[n] = row

    # --- grafica de convergencia (n=81) ---
    ax.set_xlabel('Iteracion')
    ax.set_ylabel('Residuo relativo ||r||/||b||')
    ax.set_title('Convergencia iterativa - Jacobi vs Gauss-Seidel  (n = 81)')
    ax.grid(True, which='both', alpha=0.4)
    ax.legend()
    plt.tight_layout()
    import os
    import tempfile
    os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'), exist_ok=True)
    out_fig = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'residual_convergence.png')
    # Fallback to temp dir if permission denied
    try:
        plt.savefig(out_fig, dpi=150)
    except PermissionError:
        out_fig = os.path.join(tempfile.gettempdir(), 'residual_convergence.png')
        plt.savefig(out_fig, dpi=150)
    print(f"\nGrafica guardada en: {out_fig}")
    return results


if __name__ == '__main__':
    run_all([41, 81, 161, 321])
