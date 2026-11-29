"""Condiciones de contorno para problemas 1D.

Solo almacenan y validan los datos. Cómo se imponen en el sistema lineal lo
decide cada modelo (ver models/diffusion_stationary.py).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DirichletBC:
    """Valor impuesto: u = value.

    Debe lanzar ValueError si ``value`` no es finito.
    """

    value: float

    def __post_init__(self) -> None:
        raise NotImplementedError("validación pendiente")


@dataclass(frozen=True)
class RobinBC:
    """Condición convectiva: -k u' = h (u - u_inf) en la frontera derecha.

    Debe lanzar ValueError si ``h`` no es finito y positivo, o si ``u_inf``
    no es finito.
    """

    h: float
    u_inf: float

    def __post_init__(self) -> None:
        raise NotImplementedError("validación pendiente")
