"""Condiciones de contorno para problemas 1D.

Solo almacenan y validan los datos. Cómo se imponen en el sistema lineal lo
decide cada modelo (ver models/diffusion_stationary.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")


@dataclass(frozen=True)
class DirichletBC:
    """Valor impuesto: u = value."""

    value: float

    def __post_init__(self) -> None:
        _require_finite("value", self.value)


@dataclass(frozen=True)
class RobinBC:
    """Condición convectiva en la frontera derecha: -k u' = h (u - u_inf).

    ``h`` es el coeficiente de transferencia de calor (> 0) y ``u_inf`` la
    temperatura del medio exterior.
    """

    h: float
    u_inf: float

    def __post_init__(self) -> None:
        _require_finite("h", self.h)
        if self.h <= 0.0:
            raise ValueError(f"h must be positive, got {self.h!r}")
        _require_finite("u_inf", self.u_inf)
