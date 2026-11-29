"""Compara Newton propio y root_scalar en una ecuación escalar."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root_scalar
from minipde import newton_scalar


def f(x): return x**3 - x - 2.0
def df(x): return 3.0*x**2 - 1.0

result = newton_scalar(f, df, 0.0, damping=True)
brent = root_scalar(f, bracket=(1.0, 2.0), method="brentq", xtol=1e-12)
print("Newton amortiguado:", result.x[0], result.converged, result.iterations, result.message)
print("Brent (SciPy):       ", brent.root, brent.converged, brent.iterations)
plt.semilogy(result.residual_history, "o-", label="Newton amortiguado")
plt.xlabel("Iteración"); plt.ylabel("|f(x)|"); plt.grid(True); plt.legend(); plt.tight_layout(); plt.show()
