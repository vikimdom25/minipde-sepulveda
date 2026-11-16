"""
operators.py - Operadores de diferencias finitas para minipde.

Todos los esquemas son de orden O(h**2):

Primera derivada
----------------
* Interior : diferencias centradas
    u'_i  ≈ (u_{i+1} - u_{i-1}) / (2 h)

* Borde izquierdo : diferencias adelantadas de orden 2
    u'_0  ≈ (-3 u_0  + 4 u_1  - u_2 ) / (2 h)

* Borde derecho   : diferencias atrasadas de orden 2
    u'_n  ≈ ( u_{n-2} - 4 u_{n-1} + 3 u_n) / (2 h)

Segunda derivada
----------------
* Interior : diferencias centradas
    u''_i ≈ (u_{i-1} - 2 u_i + u_{i+1}) / h**2

* Borde izquierdo : diferencias adelantadas de orden 2
    u''_0 ≈ (2 u_0 - 5 u_1 + 4 u_2 - u_3) / h**2

* Borde derecho   : diferencias atrasadas de orden 2
    u''_n ≈ (-u_{n-3} + 4 u_{n-2} - 5 u_{n-1} + 2 u_n) / h**2
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------


def _validate_inputs(u: np.ndarray, h: float, min_points: int) -> None:
    """Valida los argumentos comunes de los operadores de bajo nivel."""
    if u.ndim != 1:
        raise ValueError(
            f"u debe ser un arreglo 1-D, pero tiene {u.ndim} dimensiones."
        )
    if len(u) < min_points:
        raise ValueError(
            f"Se necesitan al menos {min_points} puntos, "
            f"pero u tiene {len(u)} elementos."
        )
    if h <= 0.0:
        raise ValueError(
            f"El espaciado h debe ser positivo, pero se recibió h={h}."
        )


def _check_uniform(x: np.ndarray) -> float:
    """
    Verifica que ``x`` sea una malla uniforme y retorna el espaciado ``h``.

    Parameters
    ----------
    x : np.ndarray
        Arreglo 1-D de nodos de la malla.

    Returns
    -------
    float
        Espaciado uniforme ``h = x[1] - x[0]``.

    Raises
    ------
    ValueError
        Si los nodos no están igualmente espaciados (tolerancia relativa 1e-10).
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError(
            f"x debe ser un arreglo 1-D, pero tiene {x.ndim} dimensiones."
        )
    diffs = np.diff(x)
    if not np.allclose(diffs, diffs[0], rtol=1e-10, atol=0.0):
        raise ValueError(
            "x debe ser una malla uniforme, pero los espaciados no son constantes."
        )
    return float(diffs[0])


# ---------------------------------------------------------------------------
# Primera derivada  –  O(h**2)  –  API de bajo nivel
# ---------------------------------------------------------------------------


def diff1(u: np.ndarray, h: float) -> np.ndarray:
    """
    Aproxima la primera derivada de ``u`` con orden O(h**2).

    Utiliza diferencias centradas en los nodos interiores y esquemas
    adelantado/atrasado de orden 2 en los bordes izquierdo y derecho,
    respectivamente.

    Parameters
    ----------
    u : np.ndarray
        Valores de la función en los nodos de una malla uniforme 1-D.
        Debe tener al menos 3 elementos.
    h : float
        Espaciado uniforme de la malla (``h > 0``).

    Returns
    -------
    np.ndarray
        Arreglo de la misma forma que ``u`` con la aproximación de ``u'``
        en cada nodo.

    Raises
    ------
    ValueError
        Si ``u`` no es 1-D, tiene menos de 3 elementos o ``h <= 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from minipde.mesh import uniform_mesh_1d, mesh_spacing
    >>> x = uniform_mesh_1d(0.0, 1.0, 11)
    >>> h = mesh_spacing(0.0, 1.0, 11)
    >>> du = diff1(np.sin(x), h)   # ≈ cos(x)
    """
    _validate_inputs(u, h, min_points=3)

    du = np.empty_like(u)

    # Borde izquierdo – diferencias adelantadas O(h**2)
    du[0] = (-3.0 * u[0] + 4.0 * u[1] - u[2]) / (2.0 * h)

    # Nodos interiores – diferencias centradas O(h**2)
    du[1:-1] = (u[2:] - u[:-2]) / (2.0 * h)

    # Borde derecho – diferencias atrasadas O(h**2)
    du[-1] = (u[-3] - 4.0 * u[-2] + 3.0 * u[-1]) / (2.0 * h)

    return du


# ---------------------------------------------------------------------------
# Segunda derivada  –  O(h**2)  –  API de bajo nivel
# ---------------------------------------------------------------------------


def diff2(u: np.ndarray, h: float) -> np.ndarray:
    """
    Aproxima la segunda derivada de ``u`` con orden O(h**2).

    Utiliza diferencias centradas en los nodos interiores y esquemas
    adelantado/atrasado de orden 2 en los bordes izquierdo y derecho,
    respectivamente.

    Parameters
    ----------
    u : np.ndarray
        Valores de la función en los nodos de una malla uniforme 1-D.
        Debe tener al menos 4 elementos (requerido por los esquemas de
        borde de la segunda derivada).
    h : float
        Espaciado uniforme de la malla (``h > 0``).

    Returns
    -------
    np.ndarray
        Arreglo de la misma forma que ``u`` con la aproximación de ``u''``
        en cada nodo.

    Raises
    ------
    ValueError
        Si ``u`` no es 1-D, tiene menos de 4 elementos o ``h <= 0``.

    Examples
    --------
    >>> import numpy as np
    >>> from minipde.mesh import uniform_mesh_1d, mesh_spacing
    >>> x = uniform_mesh_1d(0.0, 1.0, 11)
    >>> h = mesh_spacing(0.0, 1.0, 11)
    >>> d2u = diff2(np.sin(x), h)   # ≈ -sin(x)
    """
    _validate_inputs(u, h, min_points=4)

    h2 = h * h
    d2u = np.empty_like(u)

    # Borde izquierdo – diferencias adelantadas O(h**2)
    d2u[0] = (2.0 * u[0] - 5.0 * u[1] + 4.0 * u[2] - u[3]) / h2

    # Nodos interiores – diferencias centradas O(h**2)
    d2u[1:-1] = (u[:-2] - 2.0 * u[1:-1] + u[2:]) / h2

    # Borde derecho – diferencias atrasadas O(h**2)
    d2u[-1] = (-u[-4] + 4.0 * u[-3] - 5.0 * u[-2] + 2.0 * u[-1]) / h2

    return d2u


# ---------------------------------------------------------------------------
# Primera y segunda derivada  –  API de alto nivel (acepta malla x)
# ---------------------------------------------------------------------------


def first_derivative(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """
    Aproxima la primera derivada de ``u`` con orden O(h**2).

    Interfaz de alto nivel que acepta la malla ``x`` directamente, verifica
    que sea uniforme y delega el cálculo a :func:`diff1`.

    Parameters
    ----------
    x : np.ndarray
        Nodos de la malla uniforme 1-D.
    u : np.ndarray
        Valores de la función en los nodos de ``x``.

    Returns
    -------
    np.ndarray
        Arreglo de la misma forma que ``u`` con la aproximación de ``u'``
        en cada nodo.

    Raises
    ------
    ValueError
        Si ``x`` no es una malla uniforme, o si los argumentos no son
        válidos para :func:`diff1`.

    Examples
    --------
    >>> import numpy as np
    >>> from minipde import uniform_grid, first_derivative
    >>> x = uniform_grid(0.0, 1.0, 11)
    >>> du = first_derivative(x, np.sin(x))   # ≈ cos(x)
    """
    h = _check_uniform(np.asarray(x, dtype=float))
    return diff1(np.asarray(u, dtype=float), h)


def second_derivative(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    """
    Aproxima la segunda derivada de ``u`` con orden O(h**2).

    Interfaz de alto nivel que acepta la malla ``x`` directamente, verifica
    que sea uniforme y delega el cálculo a :func:`diff2`.

    Parameters
    ----------
    x : np.ndarray
        Nodos de la malla uniforme 1-D.
    u : np.ndarray
        Valores de la función en los nodos de ``x``.

    Returns
    -------
    np.ndarray
        Arreglo de la misma forma que ``u`` con la aproximación de ``u''``
        en cada nodo.

    Raises
    ------
    ValueError
        Si ``x`` no es una malla uniforme, o si los argumentos no son
        válidos para :func:`diff2`.

    Examples
    --------
    >>> import numpy as np
    >>> from minipde import uniform_grid, second_derivative
    >>> x = uniform_grid(0.0, 1.0, 11)
    >>> d2u = second_derivative(x, np.sin(x))   # ≈ -sin(x)
    """
    h = _check_uniform(np.asarray(x, dtype=float))
    return diff2(np.asarray(u, dtype=float), h)
