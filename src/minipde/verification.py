"""Numerical verification utilities for minipde."""

from __future__ import annotations

import numpy as np


def max_error(numerical: np.ndarray, exact: np.ndarray) -> float:
    """
    Calcula el error máximo (norma infinito) entre dos arreglos.

    Parameters
    ----------
    numerical : array-like
        Solución numérica.
    exact : array-like
        Solución exacta (referencia).

    Returns
    -------
    float
        ``max |numerical - exact|``.

    Raises
    ------
    ValueError
        Si ``numerical`` y ``exact`` no tienen la misma forma.

    Examples
    --------
    >>> max_error([1.0, 2.0, 3.1], [1.0, 2.0, 3.0])
    0.09999999999999964
    """
    a = np.asarray(numerical, dtype=float)
    b = np.asarray(exact, dtype=float)
    if a.shape != b.shape:
        raise ValueError(
            f"numerical y exact deben tener la misma forma, "
            f"pero se recibió {a.shape} y {b.shape}."
        )
    return float(np.max(np.abs(a - b)))


def observed_order(h: np.ndarray, error: np.ndarray) -> np.ndarray:
    """
    Estima el orden de convergencia observado a partir de pares (h, error).

    Para cada par consecutivo de refinamientos calcula:

    .. math::

        p_i = \\frac{\\log(e_i / e_{i+1})}{\\log(h_i / h_{i+1})}

    Parameters
    ----------
    h : array-like, shape (m,)
        Tamaños de paso en orden decreciente (``h[0] > h[1] > ...``).
        Todos los valores deben ser positivos.
    error : array-like, shape (m,)
        Errores correspondientes a cada ``h``.
        Todos los valores deben ser positivos.

    Returns
    -------
    np.ndarray, shape (m-1,)
        Orden observado para cada par consecutivo de refinamientos.

    Raises
    ------
    ValueError
        Si ``h`` no es 1-D, si ``error`` no tiene la misma forma que ``h``,
        si ``h`` tiene menos de 2 elementos, o si algún valor de ``h``
        o ``error`` no es positivo.

    Examples
    --------
    >>> import numpy as np
    >>> h = np.array([0.1, 0.05, 0.025])
    >>> e = np.array([1e-2, 2.5e-3, 6.25e-4])  # orden 2 exacto
    >>> observed_order(h, e)
    array([2., 2.])
    """
    h = np.asarray(h, dtype=float)
    e = np.asarray(error, dtype=float)

    if h.ndim != 1:
        raise ValueError(
            f"h debe ser un arreglo 1-D, pero tiene {h.ndim} dimensiones."
        )
    if e.shape != h.shape:
        raise ValueError(
            f"error debe tener la misma forma que h, "
            f"pero se recibió error.shape={e.shape} y h.shape={h.shape}."
        )
    if h.size < 2:
        raise ValueError(
            f"Se necesitan al menos 2 pares (h, error), pero h tiene {h.size} elemento(s)."
        )
    if np.any(h <= 0):
        raise ValueError("Todos los valores de h deben ser positivos.")
    if np.any(e <= 0):
        raise ValueError("Todos los valores de error deben ser positivos.")

    return np.log(e[:-1] / e[1:]) / np.log(h[:-1] / h[1:])
