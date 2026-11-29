"""Sistema no lineal procedente de una EDP discretizada."""
import numpy as np
import matplotlib.pyplot as plt
from minipde import uniform_grid, max_error, newton_system
from minipde.nonlinear_poisson import (
    manufactured_source, nonlinear_poisson_residual, nonlinear_poisson_jacobian,
)

reaction = 10.0
x = uniform_grid(0.0, 1.0, 81)
source = lambda z: manufactured_source(z, reaction)
F = lambda u: nonlinear_poisson_residual(u, x, source, reaction)
J = lambda u: nonlinear_poisson_jacobian(u, x, reaction)
u0 = np.zeros_like(x)
result = newton_system(F, u0, J, atol=1e-11, rtol=1e-10, xtol=1e-11)
exact = np.sin(np.pi*x)
print(result.message)
print(f"Convergencia: {result.converged}; iteraciones: {result.iterations}")
print(f"Residuo final: {result.residual_history[-1]:.3e}")
print(f"Error máximo: {max_error(result.x, exact):.3e}")
print(f"Amortiguamientos: {result.damping_history}")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(x, exact, label="Exacta")
axes[0].plot(x, result.x, "o", ms=3, label="Numérica")
axes[0].set_xlabel("x"); axes[0].set_ylabel("u"); axes[0].grid(True); axes[0].legend()
axes[1].semilogy(result.residual_history, "o-")
axes[1].set_xlabel("Iteración de Newton"); axes[1].set_ylabel("||F(u)||₂"); axes[1].grid(True)
fig.tight_layout(); plt.show()
