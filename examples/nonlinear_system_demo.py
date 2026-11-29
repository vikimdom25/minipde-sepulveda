"""Newton vectorial para la intersección de un círculo y una recta."""
import numpy as np
from minipde import newton_system


def F(z):
    x, y = z
    return np.array([x*x + y*y - 1.0, x - y])


def J(z):
    x, y = z
    return np.array([[2.0*x, 2.0*y], [1.0, -1.0]])

for initial in (np.array([0.8, 0.4]), np.array([-0.8, -0.4])):
    result = newton_system(F, initial, J)
    print(f"x0={initial}: x={result.x}, ||F||={result.residual_history[-1]:.3e}, "
          f"iter={result.iterations}, converged={result.converged}")
