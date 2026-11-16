"""minipde – Mini librería de resolución de EDPs."""

from minipde.mesh import mesh_spacing, uniform_grid, uniform_mesh_1d
from minipde.operators import (
    diff1,
    diff2,
    first_derivative,
    second_derivative,
)
from minipde.verification import max_error, observed_order

__all__ = [
    # Malla
    "uniform_mesh_1d",
    "uniform_grid",
    "mesh_spacing",
    # Operadores – API de bajo nivel (reciben h)
    "diff1",
    "diff2",
    # Operadores – API de alto nivel (reciben x)
    "first_derivative",
    "second_derivative",
    # Verificación numérica
    "max_error",
    "observed_order",
]
