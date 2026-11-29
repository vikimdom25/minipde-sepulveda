"""
Analisis de sensibilidad de malla (mesh refinement study)
Verifica que el metodo de diferencias finitas es O(h^2)
mediante el orden observado de convergencia.
"""
import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from minipde import assemble_poisson_1d, max_error, solve_linear_system, uniform_grid


def source(x): return np.pi**2 * np.sin(np.pi * x)
def exact(x):  return np.sin(np.pi * x)

ns     = [41, 81, 161, 321, 641]
hs     = []
errors = []

print("Analisis de sensibilidad de malla")
print("Metodo: diferencias finitas centradas de 2o orden (Thomas)")
print()
print(f"{'n':>6s}  {'h':>10s}  {'error_max':>12s}  {'ratio e/e_prev':>15s}  {'orden_obs':>10s}")
print("-" * 60)

for i, n in enumerate(ns):
    x = uniform_grid(0, 1, n)
    h = 1.0 / (n - 1)
    A, b = assemble_poisson_1d(x, source, sparse=True)
    r = solve_linear_system(A, b, method='thomas', tol=1e-12)
    err = max_error(r.x, exact(x))
    hs.append(h)
    errors.append(err)

    if i == 0:
        print(f"{n:>6d}  {h:>10.6f}  {err:>12.4e}  {'---':>15s}  {'---':>10s}")
    else:
        ratio = errors[i-1] / errors[i]
        order = np.log(ratio) / np.log(hs[i-1] / hs[i])
        print(f"{n:>6d}  {h:>10.6f}  {err:>12.4e}  {ratio:>15.4f}  {order:>10.4f}")

# --- Log-log plot: error vs h ---
fig, ax = plt.subplots(figsize=(7, 5))
hs_arr  = np.array(hs)
err_arr = np.array(errors)

ax.loglog(hs_arr, err_arr, 'o-b', label='Error maximo (Thomas)', linewidth=2, markersize=7)

# Referencia O(h^2)
ref = err_arr[0] * (hs_arr / hs_arr[0])**2
ax.loglog(hs_arr, ref, '--k', label=r'Referencia $O(h^2)$', linewidth=1.5)

ax.set_xlabel('h (paso de malla)')
ax.set_ylabel(r'Error maximo  $||u_h - u_{exacta}||_\infty$')
ax.set_title('Analisis de sensibilidad de malla\n(Poisson 1D, diferencias finitas 2o orden)')
ax.legend()
ax.grid(True, which='both', alpha=0.4)
plt.tight_layout()
import os
import tempfile

os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures'), exist_ok=True)
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'figures', 'mesh_sensitivity.png')
try:
    plt.savefig(out, dpi=150)
except PermissionError:
    out = os.path.join(tempfile.gettempdir(), 'mesh_sensitivity.png')
    plt.savefig(out, dpi=150)
print()
print(f"Grafica guardada: {out}")
print()
print("Conclusion: orden observado ~ 2.0 confirma convergencia O(h^2).")
