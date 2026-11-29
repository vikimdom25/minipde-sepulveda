from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from minipde import assemble_poisson_1d, max_error, solve_linear_system, uniform_grid


def source(x): return np.pi**2*np.sin(np.pi*x)
def exact(x): return np.sin(np.pi*x)

def main():
    x=uniform_grid(0,1,81); A,b=assemble_poisson_1d(x,source,sparse=True)
    methods=['sparse_direct','thomas','jacobi','gauss_seidel']
    print(f"{'método':16s} {'iter':>7s} {'residuo':>12s} {'error':>12s} {'tiempo(s)':>12s}")
    for m in methods:
        r=solve_linear_system(A,b,method=m,tol=1e-9,maxiter=20000)
        print(f"{m:16s} {r.iterations:7d} {r.residual_history[-1]:12.3e} {max_error(r.x,exact(x)):12.3e} {r.elapsed:12.3e}")
        if len(r.residual_history)>1: plt.semilogy(r.residual_history,label=m)
    plt.xlabel('Iteración'); plt.ylabel('Residuo relativo'); plt.grid(True); plt.legend(); plt.tight_layout()
    out=Path(__file__).resolve().parents[1]/'figures'; out.mkdir(exist_ok=True)
    plt.savefig(out/'compare_poisson_solvers.png', dpi=150); print(f'Figura guardada en {out.name}/compare_poisson_solvers.png')
if __name__=='__main__': main()
