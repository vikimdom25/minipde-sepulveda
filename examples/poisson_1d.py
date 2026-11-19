"""
poisson_1d.py – Solución numérica de la ecuación de Poisson 1D con
                independencia de malla y comparación analítica.

Problema
--------
    -u''(x) = f(x),   x ∈ [0, 1]
    u(0) = 0,  u(1) = 0

Término fuente y solución exacta
---------------------------------
    f(x) = π² sin(π x)  →  u_exact(x) = sin(π x)

Esquemas de diferencias finitas (todos O(h²))
----------------------------------------------
    Interior (j = 1 … N-2):
        u''_j ≈ (u_{j-1} - 2 u_j + u_{j+1}) / h²      [diferencias centradas]

    Borde izquierdo (j = 0):
        u''_0 ≈ (2 u_0 - 5 u_1 + 4 u_2 - u_3) / h²    [adelantadas O(h²)]

    Borde derecho (j = N-1):
        u''_{N-1} ≈ (-u_{N-4}+4u_{N-3}-5u_{N-2}+2u_{N-1}) / h²
                                                         [atrasadas O(h²)]

    Con condiciones de Dirichlet, los valores de borde se imponen directamente
    (exactos); los esquemas de borde O(h²) están disponibles para verificación
    del operador, BCs de Neumann o métodos de puntos fantasma.

Independencia de malla
-----------------------
    La "meseta" se observa con la diferencia máxima entre la solución de la
    malla k+1 y la solución de la malla k interpolada a los mismos nodos
    (refinamiento por factor 2). Cuando esta diferencia deja de disminuir
    significativamente, la solución es independiente de la malla.

Dependencias
------------
    numpy, scipy, matplotlib  (y el paquete local `minipde`)
"""

from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")          # backend sin GUI (funciona en sandbox/CI)
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.linalg import solve_banded

# ── utilidades del paquete local ────────────────────────────────────────────
from minipde import uniform_mesh_1d, mesh_spacing, max_error, observed_order

# ============================================================================
# 1.  Problema de referencia
# ============================================================================

X_LEFT  = 0.0
X_RIGHT = 1.0
U_LEFT  = 0.0   # u(0)
U_RIGHT = 0.0   # u(1)


def f_source(x: np.ndarray) -> np.ndarray:
    """Término fuente: f(x) = π² sin(πx)."""
    return np.pi**2 * np.sin(np.pi * x)


def u_exact(x: np.ndarray) -> np.ndarray:
    """Solución analítica exacta: u(x) = sin(πx)."""
    return np.sin(np.pi * x)


# ============================================================================
# 2.  Ensamble del sistema lineal con O(h²) en todos los nodos
# ============================================================================

def build_system(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Construye la matriz A (formato banded para scipy.linalg.solve_banded)
    y el vector b para el sistema A u = b que discretiza -u'' = f con
    condiciones de Dirichlet.

    Formato de banda scipy (l=1, u=1)
    ----------------------------------
    ab tiene forma (3, N) donde:
        ab[0, j+1] = A[j, j+1]   ← superdiagonal
        ab[1, j  ] = A[j, j  ]   ← diagonal principal
        ab[2, j-1] = A[j, j-1]   ← subdiagonal

    Esquemas (todos O(h²))
    -----------------------
    * j = 0  (borde izq.): Dirichlet → fila identidad, 1·u_0 = U_LEFT
    * j = 1 … N-2 (int.) : stencil central  -u''_j = f_j
          (-u_{j-1} + 2 u_j - u_{j+1}) / h² = f_j
    * j = N-1 (borde der.): Dirichlet → fila identidad, 1·u_{N-1} = U_RIGHT
    """
    N  = len(x)
    h  = float(x[1] - x[0])
    h2 = h * h

    ab = np.zeros((3, N))
    b  = np.zeros(N)

    # ── Nodos interiores (j = 1 … N-2) ─────────────────────────────────────
    # -u''_j ≈ (-u_{j-1} + 2 u_j - u_{j+1}) / h²  =  f_j
    j = np.arange(1, N - 1)
    ab[0, j + 1] = -1.0 / h2   # A[j, j+1] → superdiag
    ab[1, j    ] =  2.0 / h2   # A[j, j]   → diag
    ab[2, j - 1] = -1.0 / h2   # A[j, j-1] → subdiag
    b[j] = f_source(x[j])

    # ── Borde izquierdo: Dirichlet ───────────────────────────────────────────
    ab[1, 0] = 1.0
    ab[0, 1] = 0.0
    b[0]     = U_LEFT

    # ── Borde derecho: Dirichlet ─────────────────────────────────────────────
    ab[1, N-1] = 1.0
    ab[2, N-2] = 0.0
    b[N-1]     = U_RIGHT

    return ab, b


def solve_poisson_1d(n_points: int) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Resuelve la ecuación de Poisson 1D en una malla de ``n_points`` nodos.

    Returns
    -------
    x       : nodos de la malla
    u_num   : solución numérica
    h       : espaciado de la malla
    """
    x      = uniform_mesh_1d(X_LEFT, X_RIGHT, n_points)
    h      = mesh_spacing(X_LEFT, X_RIGHT, n_points)
    ab, b  = build_system(x)
    u_num  = solve_banded((1, 1), ab, b)
    return x, u_num, h


# ============================================================================
# 3.  Estudio de independencia de malla
# ============================================================================

def interpolate_coarse_to_fine(
    x_coarse: np.ndarray,
    u_coarse: np.ndarray,
    x_fine:   np.ndarray,
) -> np.ndarray:
    """
    Interpola linealmente la solución de la malla gruesa a los nodos de la
    malla fina.  Válido para mallas uniformes anidadas (factor 2).
    """
    return np.interp(x_fine, x_coarse, u_coarse)


def mesh_independence_study(
    n_list: list[int],
) -> dict:
    """
    Ejecuta el solver para varias mallas y recoge:
      - Error vs. solución analítica  (‖e‖∞ y ‖e‖₂)
      - Diferencia entre mallas consecutivas  (Δu_k = ‖u_{k+1} − u_k‖∞)
        → es la métrica que muestra la meseta de independencia de malla.

    Parameters
    ----------
    n_list : list[int]
        Número de nodos para cada malla (en orden creciente).

    Returns
    -------
    dict con:
        'h'         : espaciados
        'n_list'    : número de nodos
        'err_inf'   : error L∞ vs. analítica
        'err_l2'    : error L₂ discreta vs. analítica
        'order_inf' : orden observado (L∞)
        'order_l2'  : orden observado (L₂)
        'delta_u'   : diferencia L∞ entre mallas k y k+1  (tamaño M-1)
        'h_mid'     : h de la malla más fina en cada par  (tamaño M-1)
        'n_mid'     : N de la malla más fina en cada par  (tamaño M-1)
        'solutions' : lista de (x, u_num, u_ex) por cada malla
    """
    M = len(n_list)

    h_arr       = np.empty(M)
    err_inf_arr = np.empty(M)
    err_l2_arr  = np.empty(M)
    solutions   = []

    for k, n in enumerate(n_list):
        x, u_num, h = solve_poisson_1d(n)
        u_ex        = u_exact(x)

        err_inf = max_error(u_num, u_ex)
        err_l2  = float(np.sqrt(h * np.sum((u_num - u_ex)**2)))

        h_arr[k]       = h
        err_inf_arr[k] = err_inf
        err_l2_arr[k]  = err_l2
        solutions.append((x, u_num, u_ex))

    order_inf = observed_order(h_arr, err_inf_arr)
    order_l2  = observed_order(h_arr, err_l2_arr)

    # ── Diferencia entre mallas consecutivas (meseta) ───────────────────────
    # Se interpola la solución gruesa (k) a la malla fina (k+1) y se calcula
    # la diferencia máxima: Δu_k = max|u_{fine} − interp(u_coarse)|
    delta_u = np.empty(M - 1)
    h_mid   = np.empty(M - 1)
    n_mid   = np.empty(M - 1, dtype=int)

    for k in range(M - 1):
        x_c, u_c, _ = solutions[k]
        x_f, u_f, _ = solutions[k + 1]
        u_c_on_fine  = interpolate_coarse_to_fine(x_c, u_c, x_f)
        delta_u[k]   = float(np.max(np.abs(u_f - u_c_on_fine)))
        h_mid[k]     = h_arr[k + 1]      # h de la malla más fina del par
        n_mid[k]     = n_list[k + 1]

    return {
        "h"         : h_arr,
        "n_list"    : np.array(n_list),
        "err_inf"   : err_inf_arr,
        "err_l2"    : err_l2_arr,
        "order_inf" : order_inf,
        "order_l2"  : order_l2,
        "delta_u"   : delta_u,
        "h_mid"     : h_mid,
        "n_mid"     : n_mid,
        "solutions" : solutions,
    }


# ============================================================================
# 4.  Tablas de resultados
# ============================================================================

def print_convergence_table(results: dict) -> None:
    """Imprime la tabla de convergencia en consola."""
    h         = results["h"]
    err_inf   = results["err_inf"]
    err_l2    = results["err_l2"]
    order_inf = results["order_inf"]
    order_l2  = results["order_l2"]
    n_list    = results["n_list"]

    sep = "─" * 76
    print(f"\n{'Estudio de Independencia de Malla – Poisson 1D':^76}")
    print(f"{'Problema: -u\'\'(x) = π² sin(πx),  u(0)=u(1)=0':^76}")
    print(f"{'Solución exacta: u(x) = sin(πx)':^76}")
    print(sep)
    print(f"{'N nodos':>9} {'h':>12} {'‖e‖∞':>14} {'p∞':>8} "
          f"{'‖e‖₂':>14} {'p₂':>8}")
    print(sep)
    for k, (n, hk, ei, el) in enumerate(
            zip(n_list, h, err_inf, err_l2)):
        pi_str = f"{order_inf[k-1]:.4f}" if k > 0 else "   —  "
        pl_str = f"{order_l2[k-1]:.4f}"  if k > 0 else "   —  "
        print(f"{n:>9d} {hk:>12.2e} {ei:>14.6e} {pi_str:>8} "
              f"{el:>14.6e} {pl_str:>8}")
    print(sep)
    print(f"  Orden teórico esperado: p = 2  (esquemas O(h²) en todo el dominio)")
    print()


def print_independence_table(results: dict) -> None:
    """Imprime la tabla de diferencias entre mallas consecutivas."""
    delta_u = results["delta_u"]
    n_mid   = results["n_mid"]
    h_mid   = results["h_mid"]

    sep = "─" * 52
    print(f"\n{'Diferencia entre mallas consecutivas (meseta)':^52}")
    print(f"{'Δu_k = ‖u_{k+1} − interp(u_k)‖∞':^52}")
    print(sep)
    print(f"{'N (fina)':>12} {'h (fina)':>12} {'Δu_k':>14} {'ratio':>10}")
    print(sep)
    for k, (n, hk, du) in enumerate(zip(n_mid, h_mid, delta_u)):
        ratio_str = f"{delta_u[k-1]/du:.2f}×" if k > 0 else "   —"
        print(f"{n:>12d} {hk:>12.2e} {du:>14.6e} {ratio_str:>10}")
    print(sep)
    print("  → Meseta alcanzada cuando Δu_k ≈ cte. (ratio ≈ 1)")
    print("  → Durante convergencia O(h²): ratio ≈ 4 (Δu se divide por 4")
    print("    al duplicar N, ya que el error cae como h²)")
    print()


# ============================================================================
# 5.  Visualización (4 paneles)
# ============================================================================

def _save_figure(fig: plt.Figure, name: str) -> str:
    """Guarda la figura; usa /tmp si el directorio del script es de solo lectura."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path   = os.path.join(script_dir, name)
    try:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    except PermissionError:
        import tempfile
        out_path = os.path.join(tempfile.gettempdir(), name)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def plot_results(results: dict) -> None:
    """
    Genera dos figuras:

    Figura 1 – Análisis de error vs. analítica
      (a) Soluciones numéricas vs. analítica (selección de mallas)
      (b) Error puntual por malla (escala log)
      (c) Convergencia log-log (‖e‖∞ y ‖e‖₂ vs h)

    Figura 2 – Independencia de malla
      (d) Diferencia entre mallas consecutivas Δu_k vs N (meseta)
    """
    n_list    = results["n_list"]
    solutions = results["solutions"]
    h_arr     = results["h"]
    err_inf   = results["err_inf"]
    err_l2    = results["err_l2"]
    delta_u   = results["delta_u"]
    n_mid     = results["n_mid"]
    h_mid     = results["h_mid"]

    # Paleta de colores
    cmap   = plt.cm.plasma
    colors = [cmap(i / max(len(n_list) - 1, 1)) for i in range(len(n_list))]

    # ── Selección de mallas a mostrar en la figura de soluciones ────────────
    # Mostramos como máximo 6 mallas para no saturar el gráfico
    idx_show = np.round(np.linspace(0, len(n_list) - 1, min(6, len(n_list)))).astype(int)
    idx_show = np.unique(idx_show)

    # ===========================================================================
    # FIGURA 1: Error vs. analítica
    # ===========================================================================
    fig1, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig1.suptitle(
        r"Poisson 1D:  $-u'' = \pi^2\sin(\pi x)$,  $u(0)=u(1)=0$"
        "\nComparación con solución analítica  —  esquemas O(h²) en todo el dominio",
        fontsize=12, fontweight="bold"
    )

    # ── (a) Soluciones ──────────────────────────────────────────────────────
    ax = axes[0]
    x_fine = np.linspace(X_LEFT, X_RIGHT, 2000)
    ax.plot(x_fine, u_exact(x_fine), "k-", lw=2.5, label="Analítica", zorder=10)
    for i in idx_show:
        n = n_list[i]
        x, u_num, _ = solutions[i]
        mk = "o" if n <= 50 else ""
        ax.plot(x, u_num, marker=mk, ls="--", color=colors[i],
                ms=4, lw=1.2, label=f"N={n}")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x)")
    ax.set_title("(a) Solución numérica vs. analítica")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, ls=":", alpha=0.5)

    # ── (b) Error puntual ───────────────────────────────────────────────────
    ax = axes[1]
    for i in idx_show:
        n = n_list[i]
        x, u_num, u_ex = solutions[i]
        err_pt = np.abs(u_num - u_ex)
        # evitar log(0) en los extremos
        err_pt = np.where(err_pt < 1e-16, 1e-16, err_pt)
        ax.semilogy(x, err_pt, "-", color=colors[i], lw=1.3, label=f"N={n}")
    ax.set_xlabel("x")
    ax.set_ylabel(r"$|u_{\rm num} - u_{\rm exact}|$")
    ax.set_title("(b) Error puntual por malla")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    # ── (c) Convergencia log-log ─────────────────────────────────────────────
    ax = axes[2]
    ax.loglog(h_arr, err_inf, "s-", color="steelblue",
              lw=1.8, ms=6, label=r"$\|e\|_\infty$")
    ax.loglog(h_arr, err_l2,  "^-", color="tomato",
              lw=1.8, ms=6, label=r"$\|e\|_2$")
    # Referencia O(h²)
    h_ref = np.array([h_arr[0], h_arr[-1]])
    C_inf = err_inf[0] / h_arr[0]**2
    C_l2  = err_l2[0]  / h_arr[0]**2
    ax.loglog(h_ref, C_inf * h_ref**2, "--", color="steelblue",
              lw=1, alpha=0.5, label=r"$O(h^2)$ ref.")
    ax.loglog(h_ref, C_l2  * h_ref**2, "--", color="tomato",
              lw=1, alpha=0.5)
    ax.set_xlabel("h  (espaciado de malla)")
    ax.set_ylabel("Error")
    ax.set_title("(c) Convergencia log-log")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)
    ax.invert_xaxis()   # h decrece → N crece hacia la derecha

    fig1.tight_layout()
    p1 = _save_figure(fig1, "poisson_1d_error.png")
    print(f"Figura 1 guardada en: {p1}")

    # ===========================================================================
    # FIGURA 2: Independencia de malla (meseta)
    # ===========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    fig2.suptitle(
        "Independencia de malla — Diferencia entre refinamientos consecutivos\n"
        r"$\Delta u_k = \|u_{k+1} - \mathrm{interp}(u_k)\|_\infty$",
        fontsize=12, fontweight="bold"
    )

    # ── (d-izq) Δu_k vs N — escala log-log ──────────────────────────────────
    ax = axes2[0]
    ax.loglog(n_mid, delta_u, "D-", color="darkorange",
              lw=2, ms=7, label=r"$\Delta u_k$")
    # Referencia O(h²) ≡ O(1/N²)
    N_ref = np.array([n_mid[0], n_mid[-1]], dtype=float)
    C_du  = delta_u[0] * n_mid[0]**2
    ax.loglog(N_ref, C_du / N_ref**2, "k--", lw=1.2, alpha=0.6,
              label=r"$O(N^{-2})$ ref.")
    ax.set_xlabel("N  (número de nodos)")
    ax.set_ylabel(r"$\Delta u_k$  (norma L∞)")
    ax.set_title("(d) Diferencia entre mallas — log-log")
    ax.legend(fontsize=9)
    ax.grid(True, which="both", ls=":", alpha=0.5)

    # ── (d-der) Δu_k vs N — escala lineal (meseta visible) ──────────────────
    ax = axes2[1]
    ax.plot(n_mid, delta_u, "D-", color="darkorange",
            lw=2, ms=7, label=r"$\Delta u_k$")

    # Umbral del 1 % del máximo de la solución (máx. de sin(πx) = 1)
    tol_1pct = 0.01
    ax.axhline(tol_1pct, color="green", ls="--", lw=1.3,
               label=f"1 % del máx. solución ({tol_1pct:.2f})")
    tol_01pct = 0.001
    ax.axhline(tol_01pct, color="purple", ls=":", lw=1.3,
               label=f"0.1 % del máx. solución ({tol_01pct:.3f})")

    # Sombreado de la zona "independiente" (por debajo del umbral 1 %)
    n_indep = n_mid[delta_u < tol_1pct]
    if n_indep.size > 0:
        ax.axvspan(n_indep[0], n_mid[-1], alpha=0.08, color="green",
                   label=f"Zona independiente (N≥{n_indep[0]})")

    ax.set_xlabel("N  (número de nodos)")
    ax.set_ylabel(r"$\Delta u_k$  (norma L∞)")
    ax.set_title("(e) Meseta de independencia de malla")
    ax.legend(fontsize=8)
    ax.grid(True, ls=":", alpha=0.5)
    # Escala log en Y para ver claramente la meseta de precisión de máquina
    ax.set_yscale("log")

    fig2.tight_layout()
    p2 = _save_figure(fig2, "poisson_1d_meseta.png")
    print(f"Figura 2 guardada en: {p2}")

    # plt.show()  ← descomentar cuando se ejecute con un backend interactivo


# ============================================================================
# 6.  Punto de entrada
# ============================================================================

def main() -> None:
    # Mallas: factor 2 entre cada refinamiento, desde N=6 hasta N=10241
    # (19 mallas distintas → más que suficiente para ver la meseta)
    n_list = [6, 11, 21, 41, 81, 161, 321, 641, 1281, 2561, 5121, 10241]

    print("\n" + "=" * 76)
    print("  Ecuación de Poisson 1D – Independencia de malla")
    print("=" * 76)

    results = mesh_independence_study(n_list)
    print_convergence_table(results)
    print_independence_table(results)
    plot_results(results)


if __name__ == "__main__":
    main()
