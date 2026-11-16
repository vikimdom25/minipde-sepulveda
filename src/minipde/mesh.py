"""
mesh.py - Generación de mallas espaciales para minipde.
"""

import numpy as np


def uniform_mesh_1d(x_start: float, x_end: float, n_points: int) -> np.ndarray:
    """
    Genera una malla uniforme en una dimensión.

    Parameters
    ----------
    x_start : float
        Extremo izquierdo del dominio.
    x_end : float
        Extremo derecho del dominio.
    n_points : int
        Número de puntos de la malla (incluyendo ambos extremos).

    Returns
    -------
    np.ndarray
        Arreglo 1D de longitud ``n_points`` con los nodos de la malla
        espaciados uniformemente en ``[x_start, x_end]``.

    Raises
    ------
    ValueError
        Si ``x_start >= x_end`` o si ``n_points < 2``.

    Examples
    --------
    >>> uniform_mesh_1d(0.0, 1.0, 5)
    array([0.  , 0.25, 0.5 , 0.75, 1.  ])

    >>> uniform_mesh_1d(0.0, 1.0, 11)
    array([0. , 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1. ])
    """
    if x_start >= x_end:
        raise ValueError(
            f"x_start debe ser estrictamente menor que x_end, "
            f"pero se recibió x_start={x_start} y x_end={x_end}."
        )
    if n_points < 2:
        raise ValueError(
            f"n_points debe ser al menos 2, pero se recibió n_points={n_points}."
        )

    return np.linspace(x_start, x_end, n_points)


def uniform_grid(x_start: float, x_end: float, n_points: int) -> np.ndarray:
    """
    Alias de :func:`uniform_mesh_1d`.

    Genera una malla uniforme en una dimensión. Se provee como nombre
    alternativo más corto para uso interactivo y en scripts de alto nivel.

    Parameters
    ----------
    x_start : float
        Extremo izquierdo del dominio.
    x_end : float
        Extremo derecho del dominio.
    n_points : int
        Número de puntos (incluyendo ambos extremos).

    Returns
    -------
    np.ndarray
        Arreglo 1D con los nodos uniformemente espaciados.
    """
    return uniform_mesh_1d(x_start, x_end, n_points)


def mesh_spacing(x_start: float, x_end: float, n_points: int) -> float:
    """
    Calcula el espaciado uniforme ``h`` de la malla.

    Parameters
    ----------
    x_start : float
        Extremo izquierdo del dominio.
    x_end : float
        Extremo derecho del dominio.
    n_points : int
        Número de puntos de la malla (incluyendo ambos extremos).

    Returns
    -------
    float
        Tamaño del paso ``h = (x_end - x_start) / (n_points - 1)``.
    """
    if x_start >= x_end:
        raise ValueError(
            f"x_start debe ser estrictamente menor que x_end, "
            f"pero se recibió x_start={x_start} y x_end={x_end}."
        )
    if n_points < 2:
        raise ValueError(
            f"n_points debe ser al menos 2, pero se recibió n_points={n_points}."
        )

    return (x_end - x_start) / (n_points - 1)
