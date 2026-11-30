"""Actividad 1 · Difusión estacionaria con conductividad variable.

Genera, con un único comando, todas las figuras y tablas del informe:

    python examples/activity1_diffusion.py

Salidas (rutas relativas a la raíz del repositorio):
    figures/   figuras PNG
    results/   tablas en CSV y Markdown

Experimentos:
  1. Caso manufacturado: convergencia en N = 21, 41, 81, 161 (L∞, L2, orden
     observado, residuo y defecto de balance) y comparación con la solución
     exacta.
  2. Experimento de control: Robin sin la fuente de la media celda (orden 1).
  3. Comparación de las medias de k en las interfaces (manufacturado y físico).
  4. Comparación del solver propio (Thomas) con SciPy (spsolve).
  5. Caso físico: anti-hielo electrotérmico; perfil, flujos y potencia mínima.
  6. Truncamiento frente a redondeo: refinamiento extremo (hasta ~1,3·10⁶
     nodos) del caso manufacturado, con u en su escala natural y desplazada
     +300 (como si se trabajara en kelvin).

Formulación y discretización: docs/actividad1_formulacion.md y
docs/actividad1_discretizacion.md.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from scipy.sparse.linalg import spsolve

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.linear_solvers import thomas
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    INTERFACE_METHODS,
    StationaryDiffusionProblem,
    assemble_diffusion_1d,
    assemble_tridiagonal,
    balance_defect,
    boundary_fluxes,
    face_conductivity,
    integrate_source,
    solve_diffusion_1d,
)
from minipde.verification import l2_error, max_error, observed_order, relative_residual

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"

REFINEMENT = (21, 41, 81, 161)

class _CommaFormatter(ScalarFormatter):
    """Marcas de eje con coma decimal, como el texto del informe."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _dec(value: float, fmt: str = ".1f") -> str:
    """Número formateado con coma decimal para anotaciones."""
    return format(value, fmt).replace(".", ",")


def _decimal_comma(fig) -> None:
    """Aplica la coma decimal a los ejes lineales de todas las gráficas."""
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "linear":
                axis.set_major_formatter(_CommaFormatter(useMathText=False))


# Estilo: paleta categórica de referencia (orden fijo), texto en grises.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 1.6,
        "lines.markersize": 6,
        "legend.frameon": False,
    }
)


# ---------------------------------------------------------------------------
# Definición de los casos
# ---------------------------------------------------------------------------

A_MMS = 3.0 * np.pi / 4.0


def manufactured_case():
    """k = 1 + x^2, u = 1 + sin(a x) con a = 3π/4, L = 1, h_R = 2 (adimensional)."""
    a = A_MMS

    def k(x):
        return 1.0 + x**2

    def q(x):
        return (1.0 + x**2) * a**2 * np.sin(a * x) - 2.0 * a * x * np.cos(a * x)

    def exact(x):
        return 1.0 + np.sin(a * x)

    h_r = 2.0
    u_inf = exact(1.0) + k(1.0) * a * np.cos(a) / h_r
    problem = StationaryDiffusionProblem(
        length=1.0,
        conductivity=k,
        source=q,
        left=DirichletBC(float(exact(0.0))),
        right=RobinBC(h=h_r, u_inf=float(u_inf)),
    )
    return problem, exact


@dataclass(frozen=True)
class Layer:
    name: str
    x0: float  # m
    x1: float  # m
    k: float  # W/(m K)


# Laminado del borde de ataque, de la cara interior a la exterior.
LAYERS = (
    Layer("GFRP", 0.0, 1.5e-3, 0.35),
    Layer("Calefactor", 1.5e-3, 1.7e-3, 0.30),
    Layer("Escudo Ti-6Al-4V", 1.7e-3, 2.0e-3, 6.7),
)
HEATER = LAYERS[1]


def anti_icing_case(
    q_flux: float = 20e3,  # W/m^2, potencia del calefactor por unidad de área
    h_r: float = 500.0,  # W/(m^2 K)
    t_inf: float = -20.0,  # °C
    t_in: float = -20.0,  # °C: cara interior a la temperatura de la cavidad (= T∞)
) -> StationaryDiffusionProblem:
    """Anti-hielo electrotérmico (ver docs/actividad1_formulacion.md, §2).

    La cara interior se impone a la temperatura de la cavidad no calefactada,
    que se toma igual a T∞. Es el límite h_int -> ∞ de una condición Robin
    interior y da una cota superior (conservadora) de las pérdidas hacia el
    interior; la condición adiabática habitual en la literatura da la cota
    inferior. Ver inner_boundary_study().
    """
    q_vol = q_flux / (HEATER.x1 - HEATER.x0)  # W/m^3

    def k(x):
        x = np.asarray(x, dtype=float)
        out = np.full_like(x, LAYERS[-1].k)
        for layer in reversed(LAYERS[:-1]):
            out = np.where(x < layer.x1, layer.k, out)
        return out

    def q(x):
        x = np.asarray(x, dtype=float)
        return np.where((x > HEATER.x0) & (x < HEATER.x1), q_vol, 0.0)

    return StationaryDiffusionProblem(
        length=LAYERS[-1].x1,
        conductivity=k,
        source=q,
        left=DirichletBC(t_in),
        right=RobinBC(h=h_r, u_inf=t_inf),
        breakpoints=(HEATER.x0, HEATER.x1),  # interfaces entre capas
    )


def layered_solution(x, q_flux=20e3, h_r=500.0, t_inf=-20.0, inner=("dirichlet", -20.0)):
    """Solución analítica por capas del caso anti-hielo, con distintas condiciones interiores.

    En cada capa j, con s = x - a_j:  φ(x) = φ(a_j) + q_j s  y
    u(x) = u(a_j) - [φ(a_j) s + q_j s²/2] / k_j.

    ``inner`` define la cara x = 0:
        ("dirichlet", T0)         u(0) = T0
        ("robin", h_int, T_cav)   -φ(0) = h_int (u(0) - T_cav)   (calor hacia la cavidad)
        ("adiabatic",)            φ(0) = 0
    La condición Robin exterior es afín en el parámetro libre (φ0 o u(0)), así
    que se resuelve con dos evaluaciones.
    Devuelve (u(x), φ(0), φ(L)).
    """
    q_vol = {HEATER.name: q_flux / (HEATER.x1 - HEATER.x0)}
    kind = inner[0]

    def start(p):  # p: parámetro libre -> (u(0), φ(0))
        if kind == "dirichlet":
            return inner[1], p
        if kind == "robin":
            h_int, t_cav = inner[1], inner[2]
            return t_cav - p / h_int, p
        if kind == "adiabatic":
            return p, 0.0
        raise ValueError(f"unknown inner condition {kind!r}")

    def march(p, x_eval):
        u_eval = np.empty_like(x_eval)
        u_a, phi_a = start(p)
        phi_0 = phi_a
        for layer in LAYERS:
            qj = q_vol.get(layer.name, 0.0)
            inside = (x_eval >= layer.x0) & (x_eval <= layer.x1)
            s = x_eval[inside] - layer.x0
            u_eval[inside] = u_a - (phi_a * s + 0.5 * qj * s**2) / layer.k
            t = layer.x1 - layer.x0
            u_a -= (phi_a * t + 0.5 * qj * t**2) / layer.k
            phi_a += qj * t
        return u_eval, u_a, phi_0, phi_a

    def robin_residual(p):
        _, u_L, _, phi_L = march(p, np.empty(0))
        return phi_L - h_r * (u_L - t_inf)

    r0, r1 = robin_residual(0.0), robin_residual(1.0)
    p = -r0 / (r1 - r0)
    u, _, phi_0, phi_L = march(p, np.asarray(x, dtype=float))
    return u, phi_0, phi_L


def anti_icing_exact(x, q_flux=20e3, h_r=500.0, t_inf=-20.0, t_in=-20.0):
    """Solución analítica por capas con Dirichlet interior (la del modelo)."""
    return layered_solution(x, q_flux, h_r, t_inf, ("dirichlet", t_in))[0]


# ---------------------------------------------------------------------------
# Utilidades de salida
# ---------------------------------------------------------------------------


def save_table(name: str, header: list[str], rows: list[list], title: str) -> None:
    """Guarda una tabla en CSV y en Markdown y la imprime por pantalla."""
    with open(RES_DIR / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)

    def fmt(v):
        if isinstance(v, str):
            return v
        if isinstance(v, (int, np.integer)):
            return str(v)
        return f"{v:.3e}" if (v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e4)) else f"{v:.4f}"

    lines = [f"**{title}**", "", "| " + " | ".join(header) + " |"]
    lines.append("|" + "---|" * len(header))
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    text = "\n".join(lines) + "\n"
    (RES_DIR / f"{name}.md").write_text(text, encoding="utf-8")
    print(text)

    # Versión LaTeX (booktabs + siunitx) para el informe: reports/actividad1/.
    latex_header = LATEX_HEADERS.get(name, [_latex_text(h) for h in header])
    body = [
        r"\begin{tabular}{" + "l" + "r" * (len(header) - 1) + "}",
        r"\toprule",
        " & ".join(latex_header) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        cells = [_latex_text(v) if isinstance(v, str) else rf"\num{{{fmt(v)}}}" for v in row]
        body.append(" & ".join(cells) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    (RES_DIR / f"{name}.tex").write_text(
        f"% Generado por examples/activity1_diffusion.py — no editar a mano.\n% {title}\n"
        + "\n".join(body) + "\n",
        encoding="utf-8",
    )


# Cabeceras de las tablas LaTeX (el resto de celdas se convierten con _latex_text).
LATEX_HEADERS = {
    "convergencia_manufacturado": [
        r"$N$", r"$h$", r"$E_\infty$", r"$E_2$", r"$p_\infty$", r"$p_2$",
        r"$\lVert A\mathbf{u}-\mathbf{b}\rVert_2/\lVert\mathbf{b}\rVert_2$",
        r"$\delta_\mathrm{bal}$",
    ],
    "control_robin": [
        r"$N$", r"$h$", r"$E_\infty$ (media celda)", r"$p$", r"$E_\infty$ (sin $Q_M$)", r"$p$",
    ],
    "medias_interfaz": [
        r"Caso", r"$k_{i+1/2}$", r"$E_\infty$, $N=21$", r"$E_\infty$, $N=161$",
        r"$p$ ($81\to161$)",
    ],
    "solvers": [
        r"Caso", r"$N$",
        r"$\lVert\mathbf{u}_T-\mathbf{u}_S\rVert_\infty/\lVert\mathbf{u}_S\rVert_\infty$",
        r"Residuo Thomas", r"Residuo SciPy", r"$\kappa_2(A)$", r"$t_T$ [ms]", r"$t_S$ [ms]",
    ],
    "anti_hielo_resumen": [r"Magnitud", r"Valor", r"Unidades"],
    "anti_hielo_potencia_minima": [
        r"$h_R$ [\si{W.m^{-2}.K^{-1}}]", r"$q''_\mathrm{min}$ [\si{W.m^{-2}}]",
        r"$q''_\mathrm{min}$ [\si{kW.m^{-2}}]",
    ],
    "redondeo": [
        r"$N$", r"$h$", r"\emph{midpoint} ($u$)", r"\emph{midpoint} ($u+300$)",
        r"\emph{h.\ integral} ($u$)", r"\emph{h.\ integral} ($u+300$)",
    ],
    "flujos_frontera": [
        r"$N$", r"$h$", r"$|\phi_0-\phi(0)|$", r"$p$", r"$|\phi_L-\phi(L)|$", r"$p$",
    ],
    "anti_hielo_condicion_interior": [
        r"Condición en la cara interior", r"$T_\mathrm{sup}$ [\si{\celsius}]",
        r"Pérdida interior [\%]", r"$q''_\mathrm{min}$ [\si{kW.m^{-2}}]",
    ],
    "alineacion_barrido": [
        r"Geom.", r"Mec.", r"Descripción", r"$E_\infty$, $N{=}21$", r"$E_\infty$, $N{=}161$",
        r"máx $E_\infty$", r"mediana $E_\infty$", r"pendiente", r"máx $\Delta\phi(L)/q''$",
    ],
    "alineacion_manufacturado": [
        r"Mec.", r"Descripción", r"$E_\infty$, $N{=}21$", r"$E_\infty$, $N{=}161$",
        r"$p$ ($81\to161$)",
    ],
    "alineacion_coste": [r"Mec.", r"Descripción", r"$N{=}161$ [ms]", r"$N{=}100\,001$ [ms]"],
    "redondeo_consistencia": [
        r"$N$", r"dispersión de $\Delta x$", r"$k/\Delta x_\mathrm{nominal}$",
        r"$k/\Delta x_\mathrm{real}$", r"\emph{h.\ integral}",
    ],
}

_LATEX_REPLACEMENTS = (
    ("\\", r"\textbackslash{}"), ("%", r"\%"), ("&", r"\&"), ("_", r"\_"), ("#", r"\#"),
    ("— (redondeo)", "--- (redondeo)"), ("—", "---"), ("–", "--"),
    ("−φ(0)", r"$-\phi(0)$"), ("φ(L)", r"$\phi(L)$"), ("φ", r"$\phi$"),
    ("T∞", r"$T_\infty$"), ("∞", r"$\infty$"), ("q''", r"$q''$"), ("h\\_R", r"$h_R$"),
    ("W/m²", r"\si{W.m^{-2}}"), ("°C", r"\si{\celsius}"), ("−", "$-$"),
    ("∫", r"$\int$"), ("≥", r"$\ge$"), ("T₀", r"$T_0$"), ("T\\_cav", r"$T_\mathrm{cav}$"),
    ("h\\_int", r"$h_\mathrm{int}$"), ("T\\_sup", r"$T_\mathrm{sup}$"), ("W/(m²K)", r"\si{W.m^{-2}.K^{-1}}"),
)


def _latex_text(s: str) -> str:
    """Convierte un texto de tabla (con Unicode) en LaTeX compatible con pdflatex."""
    for old, new in _LATEX_REPLACEMENTS:
        s = s.replace(old, new)
    return s


def orders(h, e) -> list:
    """Orden observado entre mallas consecutivas, para tablas ('—' en la primera)."""
    return ["—"] + [float(v) for v in observed_order(h, e)]


def solution_residual(sol) -> float:
    """||b - A u|| / ||b|| del sistema con el que se obtuvo la solución."""
    return relative_residual(sol.system.to_sparse(), sol.u, sol.system.rhs)


def solve_without_half_cell_source(problem, n):
    """Control: Robin sin Q_M (equivale a la diferencia hacia atrás)."""
    x = np.linspace(0.0, problem.length, n)
    s = assemble_diffusion_1d(problem, x)
    s.rhs[-1] -= integrate_source(x, problem.source)[-1]
    return x, thomas(s.lower, s.diag, s.upper, s.rhs)


# ---------------------------------------------------------------------------
# 1–2. Caso manufacturado: convergencia y control
# ---------------------------------------------------------------------------


def manufactured_study():
    problem, exact = manufactured_case()
    # Flujos exactos φ = -k u' en las fronteras (u' = a cos(a x), k = 1 + x²).
    phi0_exact = -problem.conductivity(0.0) * A_MMS
    phiL_exact = -problem.conductivity(1.0) * A_MMS * np.cos(A_MMS)
    h, e_inf, e_l2, res, bal, e_ctrl, e_phi0, e_phiL = [], [], [], [], [], [], [], []
    for n in REFINEMENT:
        sol = solve_diffusion_1d(problem, n)
        ue = exact(sol.x)
        h.append(sol.x[1] - sol.x[0])
        e_inf.append(max_error(sol.u, ue))
        e_l2.append(l2_error(sol.x, sol.u, ue))
        res.append(solution_residual(sol))
        bal.append(balance_defect(sol))
        phi0, phiL = boundary_fluxes(sol)
        e_phi0.append(abs(phi0 - phi0_exact))
        e_phiL.append(abs(phiL - phiL_exact))
        xc, uc = solve_without_half_cell_source(problem, n)
        e_ctrl.append(max_error(uc, exact(xc)))

    p_inf, p_l2 = orders(h, e_inf), orders(h, e_l2)
    save_table(
        "convergencia_manufacturado",
        ["N", "h", "Error L∞", "Error L2", "p (L∞)", "p (L2)", "Residuo ‖Au−b‖/‖b‖", "Balance"],
        [
            [n, h[i], e_inf[i], e_l2[i], p_inf[i], p_l2[i], res[i], bal[i]]
            for i, n in enumerate(REFINEMENT)
        ],
        "Tabla 1. Caso manufacturado (k_{i+1/2} = dx/∫dx/k, solver de Thomas)",
    )
    save_table(
        "control_robin",
        ["N", "h", "Error L∞ (media celda)", "p", "Error L∞ (sin Q_M)", "p"],
        [
            [n, h[i], e_inf[i], p_inf[i], e_ctrl[i], orders(h, e_ctrl)[i]]
            for i, n in enumerate(REFINEMENT)
        ],
        "Tabla 2. Experimento de control: Robin sin la fuente de la media celda",
    )
    # δ_bal es, por la suma telescópica, la suma de los residuos de las filas
    # 1..M: confirma la conservación pero no aporta información independiente.
    # La verificación no tautológica del balance es comparar los flujos de
    # frontera calculados con los exactos.
    save_table(
        "flujos_frontera",
        ["N", "h", "error φ(0)", "p", "error φ(L)", "p"],
        [
            [n, h[i], e_phi0[i], orders(h, e_phi0)[i], e_phiL[i], orders(h, e_phiL)[i]]
            for i, n in enumerate(REFINEMENT)
        ],
        "Tabla 1b. Caso manufacturado: error en los flujos de frontera "
        f"(exactos: φ(0) = {phi0_exact:.6f}, φ(L) = {phiL_exact:.6f})",
    )

    # Figura 1: solución numérica frente a manufacturada.
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    xf = np.linspace(0.0, 1.0, 400)
    ax.plot(xf, exact(xf), color=INK_2, lw=1.2, label="Manufacturada $u(x)=1+\\sin(3\\pi x/4)$")
    sol = solve_diffusion_1d(problem, REFINEMENT[0])
    ax.plot(sol.x, sol.u, "o", color=BLUE, mec="white", mew=1.0, ms=6.5,
            label=f"Numérica (N = {REFINEMENT[0]})")
    ax.set_xlabel("x [–]")
    ax.set_ylabel("u [–]")
    ax.set_title("Caso manufacturado: k(x) = 1 + x², Dirichlet en x=0, Robin en x=1",
                 loc="left", color=INK)
    ax.legend(loc="lower center")
    fig.tight_layout()
    _decimal_comma(fig)
    fig.savefig(FIG_DIR / "manufacturado_solucion.png")
    plt.close(fig)

    # Figura 2: convergencia log-log con referencia h².
    h_arr = np.asarray(h)
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.loglog(h_arr, e_inf, "o-", color=BLUE, label="L∞, Robin en media celda")
    ax.loglog(h_arr, e_l2, "s-", color=AQUA, label="L2, Robin en media celda")
    ax.loglog(h_arr, e_ctrl, "^-", color=ORANGE, label="L∞, Robin sin $Q_M$ (control)")
    # Rectas de referencia desplazadas por debajo de los datos para que se vean.
    ref2 = 0.35 * e_l2[0] * (h_arr / h_arr[0]) ** 2
    ref1 = 0.35 * e_ctrl[0] * (h_arr / h_arr[0])
    ax.loglog(h_arr, ref2, "--", color=INK_2, lw=1.0)
    ax.loglog(h_arr, ref1, ":", color=INK_2, lw=1.0)
    ax.annotate("pendiente 2 ($h^2$)", (h_arr[0], ref2[0]), xytext=(6, 0),
                textcoords="offset points", color=INK_2, fontsize=9, va="center")
    ax.annotate("pendiente 1 ($h$)", (h_arr[0], ref1[0]), xytext=(6, 0),
                textcoords="offset points", color=INK_2, fontsize=9, va="center")
    ax.set_xlabel("h = Δx [–]")
    ax.set_ylabel("Error [–]")
    ax.set_title("Convergencia: caso manufacturado (N = 21 a 161)", loc="left", color=INK)
    ax.set_xlim(h_arr.min() / 1.5, h_arr.max() * 2.2)
    ax.legend(loc="lower right")
    ax.grid(True, which="minor", color=GRID, lw=0.4)
    fig.tight_layout()
    _decimal_comma(fig)
    fig.savefig(FIG_DIR / "convergencia_loglog.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Medias de k en las interfaces
# ---------------------------------------------------------------------------


def interface_study():
    rows = []
    problem, exact = manufactured_case()
    for method in INTERFACE_METHODS:
        h, e = [], []
        for n in REFINEMENT:
            sol = solve_diffusion_1d(problem, n, interface=method)
            h.append(sol.x[1] - sol.x[0])
            e.append(max_error(sol.u, exact(sol.x)))
        rows.append(["Manufacturado", method, e[0], e[-1], orders(h, e)[-1]])

    # Caso físico: referencia = solución analítica por capas.
    physical = anti_icing_case()
    for method in INTERFACE_METHODS:
        h, e = [], []
        for n in REFINEMENT:
            sol = solve_diffusion_1d(physical, n, interface=method)
            h.append(sol.x[1] - sol.x[0])
            e.append(max_error(sol.u, anti_icing_exact(sol.x)))
        p = orders(h, e)[-1] if e[-1] > 1e-9 else "— (redondeo)"
        rows.append(["Anti-hielo [°C]", method, e[0], e[-1], p])

    save_table(
        "medias_interfaz",
        ["Caso", "k en caras", "Error L∞ N=21", "Error L∞ N=161", "p (81→161)"],
        rows,
        "Tabla 3. Influencia del cálculo de k en las caras",
    )


# ---------------------------------------------------------------------------
# 4. Solver propio frente a SciPy
# ---------------------------------------------------------------------------


def solver_study():
    rows = []
    cases = {"Manufacturado": manufactured_case()[0], "Anti-hielo": anti_icing_case()}
    for name, problem in cases.items():
        for n in REFINEMENT:
            out = {}
            for solver in ("thomas", "scipy"):
                t0 = time.perf_counter()
                for _ in range(20):
                    sol = solve_diffusion_1d(problem, n, solver=solver)
                out[solver] = (sol, (time.perf_counter() - t0) / 20)
            a, b = out["thomas"][0], out["scipy"][0]
            cond = np.linalg.cond(a.system.to_sparse().toarray())
            rows.append([
                name, n,
                float(np.max(np.abs(a.u - b.u)) / np.max(np.abs(b.u))),
                solution_residual(a), solution_residual(b),
                float(cond),
                out["thomas"][1] * 1e3, out["scipy"][1] * 1e3,
            ])
    save_table(
        "solvers",
        ["Caso", "N", "‖u_T − u_S‖∞/‖u_S‖∞", "Residuo Thomas", "Residuo SciPy", "κ₂(A)",
         "t Thomas [ms]", "t SciPy [ms]"],
        rows,
        "Tabla 4. Thomas (MiniPDE) frente a scipy.sparse.linalg.spsolve "
        "(tiempo total: ensamblaje + resolución)",
    )


# ---------------------------------------------------------------------------
# 5. Caso físico: anti-hielo electrotérmico
# ---------------------------------------------------------------------------


def surface_temperature(q_flux: float, h_r: float, n: int = 161) -> float:
    return float(solve_diffusion_1d(anti_icing_case(q_flux=q_flux, h_r=h_r), n).u[-1])


def minimum_power(h_r: float) -> float:
    """q'' tal que T_superficie = 0 °C. T_sup es afín en q'' (problema lineal)."""
    t0 = surface_temperature(0.0, h_r)
    slope = surface_temperature(1.0e4, h_r) - t0
    return -t0 / slope * 1.0e4


def shade_layers(ax, y_top, y_bottom):
    """Sombrea las capas; las estrechas llevan la etiqueta en vertical."""
    tones = ("#f4f4f4", "#e6e6e6", "#d6d6d6")
    for layer, tone in zip(LAYERS, tones):
        ax.axvspan(layer.x0 * 1e3, layer.x1 * 1e3, color=tone, lw=0, zorder=0)
        xc = (layer.x0 + layer.x1) / 2 * 1e3
        if layer.x1 - layer.x0 > 0.5e-3:
            ax.text(xc, y_top, f"{layer.name}\nk = {_dec(layer.k, 'g')} W/(m·K)",
                    ha="center", va="top", fontsize=8, color=INK_2)
        else:
            label = layer.name.replace("Escudo ", "")
            ax.text(xc, y_bottom, f"{label}\nk = {_dec(layer.k, 'g')} W/(m·K)",
                    ha="center", va="bottom", rotation=90, fontsize=7.5, color=INK_2)


def physical_study():
    problem = anti_icing_case()
    n = REFINEMENT[-1]
    sol = solve_diffusion_1d(problem, n)
    phi_0, phi_L = boundary_fluxes(sol)
    generated = 20e3
    i_max = int(np.argmax(sol.u))

    save_table(
        "anti_hielo_resumen",
        ["Magnitud", "Valor", "Unidades"],
        [
            ["T superficie exterior", float(sol.u[-1]), "°C"],
            ["T máxima", float(sol.u[i_max]), "°C"],
            ["Posición de T máxima", float(sol.x[i_max] * 1e3), "mm"],
            ["Potencia generada q''", generated, "W/m²"],
            ["Flujo al aire φ(L)", phi_L, "W/m²"],
            ["Flujo hacia el interior −φ(0)", -phi_0, "W/m²"],
            ["Fracción perdida hacia el interior", -phi_0 / generated * 100, "%"],
            ["Defecto de balance", balance_defect(sol), "–"],
            ["Error máx. frente a la solución analítica por capas",
             max_error(sol.u, anti_icing_exact(sol.x)), "°C"],
            ["q'' mínima (T_sup = 0 °C, h_R = 500)", minimum_power(500.0), "W/m²"],
        ],
        f"Tabla 5. Anti-hielo electrotérmico (N = {n}, q'' = 20 kW/m², h_R = 500 W/(m²K), "
        "T∞ = −20 °C, T₀ = T∞ = −20 °C)",
    )

    # Figura 3: perfil de temperatura con las capas.
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y_top = sol.u.max() + 9.0
    y_bottom = min(sol.u.min(), 0.0) - 10.0
    shade_layers(ax, y_top - 0.5, y_bottom + 0.6)
    xf = np.linspace(0.0, problem.length, 801)
    ax.plot(xf * 1e3, anti_icing_exact(xf), color=INK_2, lw=1.2, label="Analítica por capas")
    coarse = solve_diffusion_1d(problem, REFINEMENT[0])
    ax.plot(coarse.x * 1e3, coarse.u, "o", color=BLUE, mec="white", mew=1.0, ms=6.5,
            label=f"Numérica (N = {REFINEMENT[0]})")
    ax.axhline(0.0, color=INK_2, lw=0.9, ls="--", label="0 °C (congelación)")
    ax.legend(loc="lower left", bbox_to_anchor=(0.12, 0.0))
    ax.annotate(f"T sup = {_dec(sol.u[-1])} °C", (sol.x[-1] * 1e3, sol.u[-1]),
                xytext=(-8, -22), textcoords="offset points", ha="right", fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax.annotate(f"T máx = {_dec(sol.u[i_max])} °C", (sol.x[i_max] * 1e3, sol.u[i_max]),
                xytext=(-105, 12), textcoords="offset points", fontsize=9, color=INK,
                arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.8})
    ax.set_xlim(0.0, problem.length * 1e3)
    ax.set_ylim(y_bottom, y_top)
    ax.set_xlabel("x: distancia desde la cara interior [mm]")
    ax.set_ylabel("Temperatura [°C]")
    ax.set_title("Anti-hielo: q'' = 20 kW/m², $h_R$ = 500 W/(m²K), T∞ = T₀ = −20 °C",
                 loc="left", color=INK, fontsize=10)
    ax.grid(False, axis="x")
    fig.tight_layout()
    _decimal_comma(fig)
    fig.savefig(FIG_DIR / "anti_hielo_perfil.png")
    plt.close(fig)

    # Figura 4: temperatura de superficie frente a la potencia, para varios h_R.
    q_range = np.linspace(0.0, 40e3, 41)
    h_values = (250.0, 500.0, 1000.0)
    rows = []
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for h_r, color in zip(h_values, (AQUA, BLUE, ORANGE)):
        ts = [surface_temperature(qf, h_r, n=41) for qf in q_range]
        q_min = minimum_power(h_r)
        rows.append([h_r, q_min, q_min / 1e3])
        ax.plot(q_range / 1e3, ts, color=color, label=f"$h_R$ = {h_r:g} W/(m²K)")
        ax.plot(q_min / 1e3, 0.0, "o", color=color, mec="white", mew=1.0, ms=7)
    ax.axhline(0.0, color=INK_2, lw=0.9, ls="--")
    ax.set_xlabel("Potencia del calefactor q'' [kW/m²]")
    ax.set_ylabel("Temperatura de la superficie exterior [°C]")
    ax.set_title("Potencia mínima anti-hielo (puntos: $T_\\mathrm{sup}$ = 0 °C)", loc="left", color=INK)
    ax.legend(loc="upper left")
    fig.tight_layout()
    _decimal_comma(fig)
    fig.savefig(FIG_DIR / "anti_hielo_potencia_minima.png")
    plt.close(fig)

    save_table(
        "anti_hielo_potencia_minima",
        ["h_R [W/(m²K)]", "q'' mínima [W/m²]", "q'' mínima [kW/m²]"],
        rows,
        "Tabla 6. Potencia mínima para mantener la superficie a 0 °C (T∞ = −20 °C)",
    )


def inner_boundary_study():
    """Sensibilidad a la condición de la cara interior (solución analítica por capas).

    En la literatura de protección electrotérmica la cara interior suele
    tratarse como adiabática (Bennani et al. 2023; Bu et al. 2020): cota
    INFERIOR de las pérdidas. Una Dirichlet a la temperatura de la cavidad es el
    límite h_int -> ∞ de una Robin interior: cota SUPERIOR. Entre ambas, una
    Robin con convección natural en la cavidad (h_int ~ 2-10 W/(m²K)).
    """
    t_inf, h_r, q_ref = -20.0, 500.0, 20e3
    variants = [
        ("Adiabática (estándar en la literatura)", ("adiabatic",)),
        ("Robin, h_int = 5 W/(m²K), T_cav = T∞", ("robin", 5.0, t_inf)),
        ("Robin, h_int = 50 W/(m²K), T_cav = T∞", ("robin", 50.0, t_inf)),
        ("Dirichlet T₀ = T∞ (caso base)", ("dirichlet", t_inf)),
        ("Dirichlet T₀ = 5 °C (versión anterior)", ("dirichlet", 5.0)),
    ]
    L = np.array([LAYERS[-1].x1])
    rows = []
    for label, inner in variants:
        u, phi_0, _ = layered_solution(L, q_ref, h_r, t_inf, inner)
        t0 = layered_solution(L, 0.0, h_r, t_inf, inner)[0][0]
        t1 = layered_solution(L, 1.0e4, h_r, t_inf, inner)[0][0]
        q_min = -t0 / (t1 - t0) * 1.0e4  # T_sup es afín en q''
        loss = -phi_0 / q_ref * 100
        rows.append([label, float(u[0]), 0.0 if abs(loss) < 1e-9 else float(loss), q_min / 1e3])

    # El solver (Dirichlet) debe reproducir las dos filas Dirichlet.
    for t_in, row in ((t_inf, rows[3]), (5.0, rows[4])):
        sol = solve_diffusion_1d(anti_icing_case(t_in=t_in), REFINEMENT[-1])
        assert abs(sol.u[-1] - row[1]) < 1e-8, "el solver no reproduce la solución analítica"

    save_table(
        "anti_hielo_condicion_interior",
        ["Condición en la cara interior", "T_sup [°C]", "Pérdida interior [%]",
         "q'' mínima [kW/m²]"],
        rows,
        "Tabla 9. Condición de la cara interior (q'' = 20 kW/m², h_R = 500 W/(m²K), "
        "T∞ = −20 °C; solución analítica por capas)",
    )


# ---------------------------------------------------------------------------
# 6. Truncamiento frente a redondeo
# ---------------------------------------------------------------------------


def shifted_problem(problem: StationaryDiffusionProblem, offset: float):
    """Mismo problema con u desplazada una constante (u -> u + offset).

    La ecuación y el flujo no cambian; solo los datos de temperatura. La
    solución exacta es la original + offset, así que el error de
    truncamiento es idéntico y cualquier diferencia se debe al redondeo.
    """
    return StationaryDiffusionProblem(
        length=problem.length,
        conductivity=problem.conductivity,
        source=problem.source,
        left=DirichletBC(problem.left.value + offset),
        right=RobinBC(h=problem.right.h, u_inf=problem.right.u_inf + offset),
    )


def roundoff_study():
    """Error total frente a h: truncamiento ~ C h² frente a redondeo.

    Cada fila evalúa w (u_{i-1} - 2 u_i + u_{i+1}) con w ~ k/h: una diferencia
    de orden u'' h² obtenida restando números de orden |u|. Además, np.linspace
    produce celdas cuya longitud real difiere de la nominal L/(N-1) en ~ε·N
    relativo; si w usa la longitud nominal (midpoint: k/Δx), esa inconsistencia
    de orden ε se amplifica con κ(A) ~ h⁻². harmonic_integral integra sobre la
    celda real y es consistente con la geometría. Se comparan ambos métodos.
    Para llegar a ~10⁶ nodos se usa spsolve (Thomas es un bucle en Python).
    """
    problem, exact = manufactured_case()
    offset = 300.0
    ns = [20 * 2**k + 1 for k in range(17)]
    series = [("midpoint", 0.0), ("midpoint", offset),
              ("harmonic_integral", 0.0), ("harmonic_integral", offset)]

    h, errors = [], {s: [] for s in series}
    for n in ns:
        for method, c in series:
            prob = shifted_problem(problem, c) if c else problem
            sol = solve_diffusion_1d(prob, n, interface=method, solver="scipy")
            errors[(method, c)].append(max_error(sol.u, exact(sol.x) + c))
        h.append(problem.length / (n - 1))
    h_arr = np.asarray(h)
    e = {s: np.asarray(v) for s, v in errors.items()}

    def minimum(s):
        i = int(np.argmin(e[s]))
        return f"N = {ns[i]} (E = {e[s][i]:.1e})"

    save_table(
        "redondeo",
        ["N", "h", "midpoint: E∞ (u)", "midpoint: E∞ (u+300)",
         "harmonic_integral: E∞ (u)", "harmonic_integral: E∞ (u+300)"],
        [[n, h[i]] + [e[s][i] for s in series] for i, n in enumerate(ns)],
        "Tabla 7. Truncamiento frente a redondeo (caso manufacturado, spsolve). Mínimos: "
        f"midpoint {minimum(series[0])}; harmonic_integral {minimum(series[2])}",
    )

    # Diagnóstico de la causa: mismo k en las caras, w con Δx nominal o real.
    rows = []
    for n in (20481, 327681, 1310721):
        x = uniform_grid(0.0, problem.length, n)
        dx_nominal, dx_real = problem.length / (n - 1), np.diff(x)
        Q = integrate_source(x, problem.source)
        k_mid = face_conductivity(x, problem.conductivity, "midpoint")
        k_int = face_conductivity(x, problem.conductivity, "harmonic_integral")
        row = [n, float(np.ptp(dx_real) / dx_nominal)]
        for w in (k_mid / dx_nominal, k_mid / dx_real, k_int / dx_nominal):
            s = assemble_tridiagonal(w, Q, problem.left, problem.right)
            row.append(max_error(spsolve(s.to_sparse(), s.rhs), exact(x)))
        rows.append(row)
    save_table(
        "redondeo_consistencia",
        ["N", "dispersión relativa de Δx real", "midpoint, w = k/Δx nominal",
         "midpoint, w = k/Δx real", "harmonic_integral (celda real)"],
        rows,
        "Tabla 8. Origen del redondeo amplificado: inconsistencia entre Δx nominal y real",
    )

    c_trunc = e[series[2]][0] / h_arr[0] ** 2
    eps = np.finfo(float).eps
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    styles = {series[0]: (BLUE, "o-", "midpoint, u"), series[1]: (ORANGE, "s-", "midpoint, u+300"),
              series[2]: (AQUA, "o-", "harmonic_integral, u"),
              series[3]: ("#f2a600", "s-", "harmonic_integral, u+300")}
    for s, (color, fmt, label) in styles.items():
        ax.loglog(h_arr, e[s], fmt, color=color, ms=4.5, lw=1.4, label=label)
    ax.loglog(h_arr, c_trunc * h_arr**2, "--", color=INK_2, lw=1.0, label="truncamiento ∝ $h^2$")
    ax.loglog(h_arr, eps * 302.0 / h_arr**2, ":", color=INK_2, lw=1.0,
              label="ε·302/$h^2$ (cota pesimista)")
    ax.axvspan(h_arr[3], h_arr[0] * 1.15, color="#f1f1f1", lw=0, zorder=0)
    ax.text(np.sqrt(h_arr[0] * h_arr[3]), 2e-11, "mallas de\nla actividad", ha="center",
            fontsize=8, color=INK_2)
    ax.set_ylim(1e-11, 1e-1)
    ax.set_xlabel("h = Δx [–]")
    ax.set_ylabel("Error L∞ [–]")
    ax.set_title("Truncamiento frente a redondeo (caso manufacturado)", loc="left", color=INK)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, which="minor", color=GRID, lw=0.4)
    fig.tight_layout()
    _decimal_comma(fig)
    fig.savefig(FIG_DIR / "redondeo_truncamiento.png")
    plt.close(fig)


# ---------------------------------------------------------------------------


def alignment_study() -> None:
    """Estudio de interfaces no alineadas (anexo B del informe).

    Vive en su propio script para poder ejecutarse por separado; aquí se llama
    para que un solo comando genere todas las figuras y tablas del informe.
    """
    spec = importlib.util.spec_from_file_location(
        "interface_alignment_study", Path(__file__).with_name("interface_alignment_study.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # lo exigen las dataclasses del módulo
    spec.loader.exec_module(module)
    module.main()


def main() -> None:
    # La consola de Windows usa cp1252 por defecto y no admite símbolos como ∞ o κ.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    manufactured_study()
    interface_study()
    solver_study()
    physical_study()
    inner_boundary_study()
    roundoff_study()
    alignment_study()
    print(f"Figuras guardadas en {FIG_DIR.relative_to(ROOT)}/ y tablas en "
          f"{RES_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
