"""Actividad 2 · ¿Por qué explota mi simulación? Estabilidad, precisión y coste.

Genera, con un único comando, todas las figuras y tablas del informe:

    python examples/activity2_stability.py

Salidas (rutas relativas a la raíz del repositorio):
    results.csv              todos los experimentos, una fila por caso
    results/actividad2/*.md  tablas del informe
    figures/actividad2/*.png figuras del informe

Con ``--actualizar-informe`` copia además las tablas en
reports/actividad2/informe.md, entre las marcas <!-- tabla:NOMBRE -->.

Los errores son deterministas; los tiempos dependen del equipo y cambian entre
ejecuciones. La aleatoriedad no interviene en ningún experimento.
"""

from __future__ import annotations

import argparse
import csv
import platform
import re
import statistics
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
from matplotlib.ticker import FuncFormatter, NullFormatter

from minipde.linear_solvers import solve_linear_system
from minipde.models.advection_diffusion import (
    amplification_explicit_euler,
    assemble_advection_diffusion,
    eigenvalues,
    exact_solution,
    is_explicit_euler_stable,
    mesh_parameters,
    periodic_grid,
    semidiscrete_solution,
)
from minipde.time_integration import (
    STABILITY_FUNCTIONS,
    ImplicitEulerSystem,
    explicit_euler,
    heun,
    implicit_euler_scalar,
    integrate,
    rk4,
    step_count,
)
from minipde.verification import max_error, observed_order

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures" / "actividad2"
RES_DIR = ROOT / "results" / "actividad2"
REPORT = ROOT / "reports" / "actividad2" / "informe.md"

# --- Parámetros del enunciado ---
LAM, Y0, T_ODE = -10.0, 1.0, 2.0
A_ADV, NU, T_PDE = 1.0, 0.05, 0.2
SMOOTH = {1: 1.0}  # sin(2πx)
COMPOUND = {1: 1.0, 15: 0.1}  # sin(2πx) + 0,1 sin(30πx)
INITIAL = {"suave": SMOOTH, "compuesta": COMPOUND}

METHOD_NAMES = {
    "euler_explicito": "Euler explícito",
    "euler_implicito": "Euler implícito",
    "heun": "Heun (RK2)",
    "rk4": "RK4",
}

# --- Estilo: cada método conserva color, trazo y marcador en todas las figuras ---
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
STYLE = {
    "euler_explicito": {"color": "#f47230", "marker": "o", "ls": "-"},
    "euler_implicito": {"color": "#257de0", "marker": "s", "ls": "--"},
    "heun": {"color": "#00b894", "marker": "^", "ls": "-."},
    "rk4": {"color": "#8a4fd0", "marker": "D", "ls": ":"},
}
plt.rcParams.update(
    {
        "savefig.dpi": 200,
        "font.size": 9.5,
        "axes.edgecolor": INK_2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "lines.linewidth": 1.7,
        "lines.markersize": 5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
    }
)


# ---------------------------------------------------------------------------
# Utilidades de salida
# ---------------------------------------------------------------------------

COLUMNS = (
    "parte", "caso", "metodo", "dt_nominal", "N", "dt", "M", "r", "C", "amplificacion",
    "estable", "error", "referencia_error", "error_max_trayectoria", "max_abs", "orden",
    "residuo_relativo_max", "iteraciones_por_paso", "tiempo_mediana_s",
)  # fmt: skip
ROWS: list[dict] = []


def record(**values):
    """Añade una fila a results.csv (las columnas que no aplican quedan vacías)."""
    unknown = set(values) - set(COLUMNS)
    if unknown:
        raise KeyError(f"unknown columns: {unknown}")
    ROWS.append(values)


def num(v, digits=3):
    """``digits`` cifras significativas, coma decimal; potencias de 10 fuera de [1e-2, 1e4)."""
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "sí" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(v)
    if v != 0 and not 1e-2 <= abs(v) < 1e4:
        mantissa, exponent = f"{v:.{digits - 1}e}".split("e")
        power = str(int(exponent)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"{mantissa}·10{power}".replace(".", ",").replace("-", "−")
    exponent = int(np.floor(np.log10(abs(v)))) if v else 0
    decimals = max(0, digits - 1 - exponent)
    return f"{v:.{decimals}f}".replace(".", ",").replace("-", "−")


def par(v):
    """Parámetro de entrada: hasta 4 cifras, sin ceros a la derecha."""
    return num(v) if 0 < abs(v) < 1e-2 else f"{v:.4g}".replace(".", ",").replace("-", "−")


def mpar(v):
    """Como ``par``, para usar dentro de $...$ (sin espacio tras la coma)."""
    return par(v).replace(",", "{,}")


def save_table(name, header, rows):
    # Texto a la izquierda, números a la derecha.
    text_columns = {"Método", "CI", "Solución", "Solver lineal"}
    align = ["---" if h in text_columns else "---:" for h in header]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(num(v) for v in row) + " |" for row in rows]
    text = "\n".join(lines) + "\n"
    (RES_DIR / f"{name}.md").write_text(text, encoding="utf-8")
    print(f"\n[{name}]\n{text}", end="")


def save_figure(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def comma(fig):
    """Coma decimal en los ejes lineales."""
    fmt = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    for ax in fig.axes:
        if ax.get_xscale() == "linear":
            ax.xaxis.set_major_formatter(fmt)
        if ax.get_yscale() == "linear":
            ax.yaxis.set_major_formatter(fmt)


def median_time(run, repeats=15, min_block=2e-3):
    """Mediana del tiempo de ``run()`` en segundos.

    Hace ``repeats`` mediciones tras una ejecución de calentamiento. Cada
    medición repite ``run`` hasta durar al menos ``min_block``, para que la
    resolución del reloj no domine en los casos más cortos.
    """
    run()
    start = time.perf_counter()
    run()
    once = time.perf_counter() - start
    inner = max(1, int(np.ceil(min_block / max(once, 1e-7))))
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(inner):
            run()
        samples.append((time.perf_counter() - start) / inner)
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Paso 1. Regiones de estabilidad
# ---------------------------------------------------------------------------


def stability_regions(n=601):
    """|R(z)| <= 1 en [-5, 2] x [-4, 4] con n x n puntos."""
    re_axis, im_axis = np.linspace(-5, 2, n), np.linspace(-4, 4, n)
    X, Y = np.meshgrid(re_axis, im_axis)
    Z = X + 1j * Y

    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), sharey=True, layout="constrained")
    for ax, (method, R) in zip(axes, STABILITY_FUNCTIONS.items(), strict=True):
        magnitude = np.minimum(np.abs(R(Z)), 1e3)  # acota el polo de Euler implícito
        color = STYLE[method]["color"]
        ax.contourf(X, Y, magnitude, levels=[0, 1], colors=[color], alpha=0.28)
        ax.contour(X, Y, magnitude, levels=[1], colors=[color], linewidths=1.7)
        ax.axhline(0, color=INK_2, lw=0.7)
        ax.axvline(0, color=INK_2, lw=0.7)
        # Casos del paso 2: z = λΔt con el paso efectivo.
        for dt_nominal, marker, face in [(0.05, "o", INK), (0.30, "X", "white")]:
            z = LAM * step_count(T_ODE, dt_nominal)[1]
            ax.plot(z, 0, marker, ms=7, mfc=face, mec=INK, mew=1.1,
                    label=rf"$z={mpar(z)}$ ($\Delta t_{{nom}}={mpar(dt_nominal)}$)")
        if method == "euler_implicito":
            ax.plot(1, 0, "*", ms=10, color=INK)
            ax.annotate("polo\n$z=1$", (1, 0), (1, 1.15), ha="center", fontsize=8.5,
                        arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7})
        ax.set(title=METHOD_NAMES[method], xlabel=r"Re$(z)$", aspect="equal",
               xlim=(-5, 2), ylim=(-4, 4))
        ax.grid(False)
    axes[0].set_ylabel(r"Im$(z)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    comma(fig)
    save_figure(fig, "regiones_estabilidad")


# ---------------------------------------------------------------------------
# Paso 2. Error y coste en la EDO
# ---------------------------------------------------------------------------


def ode_step(method):
    def f(t, y):
        return LAM * y

    factories = {"euler_explicito": explicit_euler, "heun": heun, "rk4": rk4}
    return implicit_euler_scalar(LAM) if method == "euler_implicito" else factories[method](f)


def ode_study():
    runs = {}
    cases = [(m, dt) for dt in (0.05, 0.30) for m in STABILITY_FUNCTIONS]
    # Alrededor del límite de Euler explícito, Δt = 2/|λ| = 0,2: por debajo, en él y por encima.
    cases += [("euler_explicito", dt) for dt in (0.19, 0.20, 0.23)]
    table = []
    for method, dt_nominal in cases:
        n, dt = step_count(T_ODE, dt_nominal)
        step = ode_step(method)
        result = integrate(step, Y0, T_ODE, n)
        exact = np.exp(LAM * result.t)
        amplification = abs(STABILITY_FUNCTIONS[method](LAM * dt))
        seconds = median_time(lambda s=step, k=n: integrate(s, Y0, T_ODE, k))
        final_error = abs(result.final - exact[-1])
        path_error = max_error(result.y, exact)
        peak = float(np.max(np.abs(result.y)))
        runs[method, dt_nominal] = result
        record(parte="2_edo", caso=f"dt_nom={dt_nominal}", metodo=method, dt_nominal=dt_nominal,
               N=n, dt=dt, amplificacion=amplification, estable=bool(amplification <= 1 + 1e-12),
               error=final_error, referencia_error="exacta en t=T",
               error_max_trayectoria=path_error, max_abs=peak, tiempo_mediana_s=seconds)
        table.append([METHOD_NAMES[method], par(dt_nominal), n, par(dt), amplification, final_error,
                      path_error, peak, 1e6 * seconds])
    header = ["Método", "Δt nom.", "N", "Δt", "\\|R(λΔt)\\|", "Error en T", "Error máx. en [0,T]",
              "máx \\|yₙ\\|", "Tiempo [µs]"]
    save_table("edo", header, table)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
    t_fine = np.linspace(0, T_ODE, 400)
    for ax, dt_nominal in zip(axes, (0.05, 0.30), strict=False):
        ax.plot(t_fine, np.exp(LAM * t_fine), color=INK, lw=2.4, alpha=0.55, label="Exacta")
        for method in STABILITY_FUNCTIONS:
            result = runs[method, dt_nominal]
            ax.plot(result.t, result.y, **STYLE[method], ms=4, lw=1.3,
                    label=METHOD_NAMES[method])
        ax.set(xlabel="$t$", ylabel="$y$", title=rf"$\Delta t_{{nom}}={mpar(dt_nominal)}$, "
               rf"$\Delta t={mpar(result.dt)}$, $z={mpar(LAM * result.dt)}$")
    axes[0].set_xlim(-0.02, 0.8)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_ylabel("$y$ (escala logarítmica fuera de [−1, 1])")
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    axes[0].legend()

    ax = axes[2]
    ax.plot(t_fine, np.exp(LAM * t_fine), color=INK, lw=2.4, alpha=0.55, label="Exacta")
    for dt_nominal, ls, mk, color in [(0.19, "-", "o", "#f9b48d"), (0.20, "--", "s", "#f47230"),
                                      (0.23, "-.", "^", "#a8420d")]:
        result = runs["euler_explicito", dt_nominal]
        ax.plot(result.t, result.y, ls=ls, marker=mk, color=color, lw=1.4,
                label=rf"$\Delta t={mpar(result.dt)}$, $R={mpar(1 + LAM * result.dt)}$")
    ax.set(xlabel="$t$", ylabel="$y$", title=r"Euler explícito en torno a $\Delta t=2/|\lambda|=0{,}2$")
    ax.set_ylim(-7, 11)
    ax.legend(loc="upper left")
    comma(fig)
    save_figure(fig, "edo_soluciones")

    # Orden observado de los cuatro métodos en régimen asintótico.
    steps = [160, 320, 640]
    for method in STABILITY_FUNCTIONS:
        errors = []
        for n in steps:
            result = integrate(ode_step(method), Y0, T_ODE, n)
            errors.append(max_error(result.y, np.exp(LAM * result.t)))
        orders = [None, *observed_order(T_ODE / np.array(steps), errors)]
        for n, e, p in zip(steps, errors, orders, strict=True):
            record(parte="2_edo", caso="orden", metodo=method, N=n, dt=T_ODE / n, error=e,
                   referencia_error="exacta, max en [0,T]", orden=p)
        print(f"orden observado {method}: {orders[-1]:.3f}")


# ---------------------------------------------------------------------------
# Paso 3. Transporte-dispersión
# ---------------------------------------------------------------------------


def pde_run(method, A, u0, t_final, n):
    """Integra U' = AU y devuelve (trayectoria, objeto paso)."""
    step = explicit_euler(lambda t, u: A @ u) if method == "euler_explicito" \
        else ImplicitEulerSystem(A)
    return integrate(step, u0, t_final, n), step


def transport_study(M=40):
    x = periodic_grid(M)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    lam = eigenvalues(M, A_ADV, NU)
    table, runs = [], {}
    for name, modes in INITIAL.items():
        u0 = exact_solution(x, 0.0, modes, A_ADV, NU)
        exact = exact_solution(x, T_PDE, modes, A_ADV, NU)
        for r_nominal in (0.40, 0.60):
            dt_nominal = r_nominal / M**2 / NU
            n, dt = step_count(T_PDE, dt_nominal)
            r, C = mesh_parameters(M, dt, A_ADV, NU)
            for method in ("euler_explicito", "euler_implicito"):
                result, step = pde_run(method, A, u0, T_PDE, n)
                growth = np.max(np.abs(STABILITY_FUNCTIONS[method](dt * lam[1:])))
                stable = is_explicit_euler_stable(r, C) if method == "euler_explicito" else True
                seconds = median_time(lambda m=method, v=u0, k=n: pde_run(m, A, v, T_PDE, k))
                error = max_error(result.final, exact)
                residual = (float(np.max(step.relative_residuals(result.y)))
                            if method == "euler_implicito" else None)
                runs[name, r_nominal, method] = result.final
                record(parte="3_transporte", caso=f"{name}, r_nom={r_nominal}", metodo=method,
                       dt_nominal=dt_nominal, N=n, dt=dt, M=M, r=r, C=C, amplificacion=growth,
                       estable=stable, error=error, referencia_error="EDP exacta en t=T",
                       max_abs=float(np.max(np.abs(result.y))), residuo_relativo_max=residual,
                       tiempo_mediana_s=seconds)
                table.append([name, METHOD_NAMES[method], par(r_nominal), n, par(dt), par(r), par(C),
                              par(C**2 - 2 * r),
                              growth, error, 1e3 * seconds])
    save_table("transporte", ["CI", "Método", "r nom.", "N", "Δt", "r", "C", "C²−2r",
                              "máxₖ \\|Gₖ\\|", "Error ∞ en T", "Tiempo [ms]"], table)

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.4), sharex=True, sharey=True,
                             layout="constrained")
    x_fine = np.linspace(0, 1, 800)
    for row, (name, modes) in zip(axes, INITIAL.items(), strict=True):
        for ax, r_nominal in zip(row, (0.40, 0.60), strict=True):
            n, dt = step_count(T_PDE, r_nominal / M**2 / NU)
            r, C = mesh_parameters(M, dt, A_ADV, NU)
            ax.plot(x_fine, exact_solution(x_fine, 0, modes, A_ADV, NU), color="#a8a8a8", lw=1,
                    label="Inicial, $t=0$")
            ax.plot(x_fine, exact_solution(x_fine, T_PDE, modes, A_ADV, NU), color=INK, lw=2.4,
                    alpha=0.55, label="Exacta, $t=0{,}2$")
            for method in ("euler_explicito", "euler_implicito"):
                ax.plot(x, runs[name, r_nominal, method], **STYLE[method], ms=3.8, lw=1.2,
                        label=METHOD_NAMES[method])
            verdict = "cumple" if is_explicit_euler_stable(r, C) else "incumple $r\\leq 1/2$"
            ax.set_title(f"CI {name} · $r={mpar(r)}$, $C={mpar(C)}$ (EE {verdict})")
    for ax in axes[1]:
        ax.set_xlabel("$x$")
    for ax in axes[:, 0]:
        ax.set_ylabel("$u(x,t)$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4)
    comma(fig)
    save_figure(fig, "transporte_perfiles")


def modal_study(M=40):
    """Amplitud y velocidad de cada modo en t = T.

    Con U^n ∝ G^n, el modo se amortigua |G|^N y viaja a velocidad -arg(G)/(2πkΔt).
    Para las soluciones continuas en t, G se sustituye por exp(μΔt).
    """
    lam = eigenvalues(M, A_ADV, NU)
    table = []
    for k, c in COMPOUND.items():
        w = 2 * np.pi * k
        modes = []  # (etiqueta, N, |G|, amplitud final, velocidad)
        for label, mu in (("Exacta (EDP)", -NU * w**2 - 1j * A_ADV * w), ("Semidiscreta", lam[k])):
            modes.append((label, None, None, c * np.exp(mu.real * T_PDE), -mu.imag / w))
        for r_nominal in (0.40, 0.60):
            n, dt = step_count(T_PDE, r_nominal / M**2 / NU)
            r = mesh_parameters(M, dt, A_ADV, NU)[0]
            for method, short in (("euler_explicito", "EE"), ("euler_implicito", "EI")):
                G = STABILITY_FUNCTIONS[method](dt * lam[k])
                modes.append((f"{short}, r = {par(r)}", n, abs(G), c * abs(G) ** n,
                              -np.angle(G) / (w * dt)))
        for label, n, growth, final, speed in modes:
            record(parte="3_modos", caso=f"k={k}", metodo=label, N=n, M=M, amplificacion=growth,
                   max_abs=float(final))
            table.append([k, label, "—" if growth is None else growth, final, num(speed, 4)])
    save_table("modos", ["k", "Solución", "\\|Gₖ\\|", "Amplitud en T", "Velocidad"], table)


def spectrum_study(M=40, long_steps=160):
    """Espectro Δtλ_k, factor |G(θ)| y crecimiento de los modos al alargar la simulación."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    lam = eigenvalues(M, A_ADV, NU)
    theta = np.linspace(0, np.pi, 400)
    k_all = np.arange(M // 2 + 1)
    cases = [(0.40, INK_2, "s"), (0.60, "#f47230", "o")]

    ax = axes[0]
    circle = np.exp(1j * np.linspace(0, 2 * np.pi, 300)) - 1
    ax.fill(circle.real, circle.imag, color=STYLE["euler_explicito"]["color"], alpha=0.15)
    ax.plot(circle.real, circle.imag, color=STYLE["euler_explicito"]["color"], lw=1.2)
    for r_nominal, color, marker in cases:
        _, dt = step_count(T_PDE, r_nominal / M**2 / NU)
        r, C = mesh_parameters(M, dt, A_ADV, NU)
        z = dt * lam
        ax.plot(z.real, z.imag, marker, color=color, ms=4, label=f"$r={mpar(r)}$, $C={mpar(C)}$")
        G = np.abs(amplification_explicit_euler(theta, r, C))
        axes[1].plot(theta / np.pi, G, color=color)
        axes[1].plot(2 * k_all / M, np.abs(1 + dt * lam[k_all]), marker, color=color, ms=4,
                     label=f"$r={mpar(r)}$, $C={mpar(C)}$")
    ax.axhline(0, color=INK_2, lw=0.6)
    ax.set(aspect="equal", xlabel=r"Re$(\Delta t\,\lambda_k)$", ylabel=r"Im$(\Delta t\,\lambda_k)$",
           title=r"Espectro y región $|1+z|\leq 1$", xlim=(-2.6, 0.3), ylim=(-1.15, 1.6))
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.axhline(1, color=INK, lw=1, ls="--")
    for k in COMPOUND:
        ax.axvline(2 * k / M, color=INK_2, lw=0.8, ls=":")
        ax.text(2 * k / M, 1.46, f" $k={k}$", color=INK, fontsize=8.5)
    ax.set(xlabel=r"$\theta/\pi$", ylabel=r"$|G(\theta)|$", ylim=(0, 1.55),
           title="Factor de amplificación de EE")
    ax.legend(loc="lower left", bbox_to_anchor=(0.12, 0.74))

    # Mismo Δt inestable, más pasos que los del enunciado: la inestabilidad latente.
    ax = axes[2]
    x = periodic_grid(M)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    n_short, dt = step_count(T_PDE, 0.60 / M**2 / NU)
    steps = np.arange(long_steps + 1)
    for (name, modes), ls, color in zip(INITIAL.items(), ("-", "--"), ("#a8420d", "#f47230"),
                                        strict=True):
        u0 = exact_solution(x, 0.0, modes, A_ADV, NU)
        result, _ = pde_run("euler_explicito", A, u0, long_steps * dt, long_steps)
        high = np.max(np.abs(np.fft.rfft(result.y, axis=1)[:, 10:]), axis=1) * 2 / M
        error = np.array([max_error(u, exact_solution(x, n * dt, modes, A_ADV, NU))
                          for n, u in enumerate(result.y)])
        first = int(np.argmax(error > 1.0))
        print(f"CI {name}: error > 1 por primera vez en n = {first}, t = {first * dt:.3f}")
        record(parte="3_latente", caso=f"{name}, primer error > 1", metodo="euler_explicito",
               N=first, dt=dt, M=M, error=error[first], referencia_error="EDP exacta")
        ax.semilogy(steps, high, color=color, ls=ls, label=f"CI {name}")
    # Malla y paso del estudio temporal (M = 80, N = 100): r = 0,64. Solo hay modo k = 1 en
    # la CI, así que todo el crecimiento sale del redondeo (su valor depende del equipo).
    fine = periodic_grid(80)
    result, _ = pde_run("euler_explicito", assemble_advection_diffusion(80, A_ADV, NU),
                        exact_solution(fine, 0.0, SMOOTH, A_ADV, NU), T_PDE, 100)
    blow_up = max_error(result.final, exact_solution(fine, T_PDE, SMOOTH, A_ADV, NU))
    print(f"EE, CI suave, M = 80, N = 100 (r = 0,64): error = {blow_up:.3g}")
    record(parte="3_latente", caso="suave, M=80, r=0.64", metodo="euler_explicito", N=100,
           dt=T_PDE / 100, M=80, r=0.64, C=0.16, estable=False, error=blow_up,
           referencia_error="EDP exacta en t=T")

    growth = abs(1 + dt * lam[M // 2])
    guide = np.array([50, long_steps])
    ax.semilogy(guide, 1e-15 * growth ** (guide - 20.0) * 3, color=INK, lw=1, ls=":",
                label=rf"$\propto |G(\pi)|^n$, $|G(\pi)|={mpar(growth)}$")
    ax.axvline(n_short, color=INK_2, lw=0.8)
    ax.text(n_short + 2, 1e7, "$T=0{,}2$", fontsize=8.5)
    ax.set(xlabel="Paso $n$", ylabel=r"Amplitud máxima, $k\geq 10$", ylim=(1e-18, 1e9),
           title=f"EE con $r={mpar(NU * dt * M**2)}$: crecimiento")
    ax.legend(loc="lower right")
    comma(fig)
    save_figure(fig, "von_neumann_espectro")


# ---------------------------------------------------------------------------
# Paso 4. Convergencia y coste
# ---------------------------------------------------------------------------


def spatial_study():
    Ms, errors = np.array([20, 40, 80]), []
    predicted = []
    for M in Ms:
        x = periodic_grid(int(M))
        A = assemble_advection_diffusion(int(M), A_ADV, NU)
        U = semidiscrete_solution(A, exact_solution(x, 0, SMOOTH, A_ADV, NU), T_PDE)
        errors.append(max_error(U, exact_solution(x, T_PDE, SMOOTH, A_ADV, NU)))
        # Diferencia de los factores complejos del modo k = 1: cota del error nodal.
        w = 2 * np.pi
        predicted.append(abs(np.exp(T_PDE * eigenvalues(int(M), A_ADV, NU)[1])
                             - np.exp(T_PDE * (-NU * w**2 - 1j * A_ADV * w))))
    orders = [None, *observed_order(1.0 / Ms, errors)]
    for M, e, p in zip(Ms, errors, orders, strict=True):
        record(parte="4_espacial", caso="suave", metodo="expm(TA)U0", M=int(M), error=e,
               referencia_error="EDP exacta en t=T", orden=p)
    save_table("convergencia_espacial", ["M", "h", "Error espacial ∞", "Predicción modal", "Orden p"],
               [[int(M), par(1 / M), e, q, "—" if p is None else num(p, 4)]
                for M, e, q, p in zip(Ms, errors, predicted, orders, strict=True)])
    return Ms, np.array(errors)


def temporal_study(M=80):
    x = periodic_grid(M)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = exact_solution(x, 0, SMOOTH, A_ADV, NU)
    reference = semidiscrete_solution(A, u0, T_PDE)
    exact = exact_solution(x, T_PDE, SMOOTH, A_ADV, NU)
    steps = np.array([100, 200, 400, 800])
    out, table = {}, []
    for method in ("euler_implicito", "euler_explicito"):
        kept, temporal, total, seconds, previous = [], [], [], [], None
        for n in steps:
            n = int(n)
            dt = T_PDE / n
            r, C = mesh_parameters(M, dt, A_ADV, NU)
            # Euler explícito: la condición se comprueba ANTES de calcular.
            if method == "euler_explicito" and not is_explicit_euler_stable(r, C):
                print(f"EE con N = {n} descartado: r = {r:.3f} > 1/2")
                record(parte="4_temporal", caso="suave", metodo=method, N=n, dt=dt, M=M, r=r, C=C,
                       estable=False, referencia_error="no se ejecuta: incumple r <= 1/2")
                table.append([METHOD_NAMES[method], n, par(dt), par(r), "inestable", "—", "—", "—", "—"])
                continue
            result, step = pde_run(method, A, u0, T_PDE, n)
            residual = (float(np.max(step.relative_residuals(result.y)))
                        if method == "euler_implicito" else None)
            e_time = max_error(result.final, reference)
            e_total = max_error(result.final, exact)
            t_med = median_time(lambda m=method, k=n: pde_run(m, A, u0, T_PDE, k))
            order = None if previous is None else float(np.log2(previous / e_time))
            previous = e_time
            for series, value in zip((kept, temporal, total, seconds),
                                     (n, e_time, e_total, t_med), strict=True):
                series.append(value)
            common = {"parte": "4_temporal", "caso": "suave", "metodo": method, "N": n, "dt": dt,
                      "M": M, "r": r, "C": C, "estable": True, "tiempo_mediana_s": t_med,
                      "residuo_relativo_max": residual}
            record(**common, error=e_time, referencia_error="expm(TA)U0", orden=order)
            record(**common, error=e_total, referencia_error="EDP exacta en t=T")
            table.append([METHOD_NAMES[method], n, par(dt), par(r), e_time,
                          "—" if order is None else num(order, 4),
                          e_total, "—" if residual is None else residual, 1e3 * t_med])
        out[method] = tuple(np.array(v) for v in (kept, temporal, total, seconds))
    save_table("convergencia_temporal", ["Método", "N", "Δt", "r", "Error temporal ∞", "Orden p",
                                         "Error total ∞", "Residuo rel. máx.", "Tiempo [ms]"], table)
    return out


def algebraic_study(M=80, n=400):
    """Euler implícito con un solver iterativo (Jacobi) de tolerancia decreciente.

    La diferencia con la solución obtenida por LU, con el mismo Δt y la misma
    malla, es el error debido solo al residuo algebraico.
    """
    x = periodic_grid(M)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = exact_solution(x, 0, SMOOTH, A_ADV, NU)
    reference = semidiscrete_solution(A, u0, T_PDE)
    direct, step = pde_run("euler_implicito", A, u0, T_PDE, n)
    temporal = max_error(direct.final, reference)
    rows = []
    for tol in (1e-3, 1e-4, 1e-6, 1e-8, 1e-10):
        iterations = []

        def jacobi(matrix, rhs, guess, tol=tol, count=iterations):
            solution = solve_linear_system(matrix, rhs, method="jacobi", tol=tol, x0=guess)
            if not solution.converged:
                raise RuntimeError("Jacobi did not converge")
            count.append(solution.iterations)
            return solution.x

        step_j = ImplicitEulerSystem(A, solve=jacobi)
        result = integrate(step_j, u0, T_PDE, n)
        residual = float(np.max(step_j.relative_residuals(result.y)))
        algebraic = max_error(result.final, direct.final)
        mean_iterations = float(np.mean(iterations))
        against_reference = max_error(result.final, reference)
        record(parte="4_algebraico", caso=f"jacobi tol={tol:g}", metodo="euler_implicito", N=n,
               dt=T_PDE / n, M=M, error=algebraic, referencia_error="EI con LU",
               residuo_relativo_max=residual, iteraciones_por_paso=mean_iterations)
        rows.append([f"Jacobi, tol = {num(tol, 1)}", residual, mean_iterations, algebraic,
                     against_reference])
    residual = float(np.max(step.relative_residuals(direct.y)))
    record(parte="4_algebraico", caso="LU", metodo="euler_implicito", N=n, dt=T_PDE / n, M=M,
           error=temporal, referencia_error="expm(TA)U0", residuo_relativo_max=residual)
    rows.append(["LU dispersa", residual, "—", "referencia", temporal])
    save_table("residuo_algebraico", ["Solver lineal", "Residuo rel. máx.", "Iter./paso",
                                      "Error algebraico ∞", "Error frente a exp(TA)U(0)"], rows)


def convergence_figure(spatial, temporal):
    Ms, e_space = spatial
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    ax = axes[0]
    h = 1.0 / Ms
    ax.loglog(h, e_space, "o-", color=INK, label=r"$\|e^{TA}U(0)-u(T)\|_\infty$")
    ax.loglog(h, 0.6 * e_space[0] * (h / h[0]) ** 2, ls=":", color=INK_2, label="pendiente 2")
    ax.set(xlabel="$h=1/M$", ylabel="Error espacial", title="Espacial ($T=0{,}2$, sin error temporal)")
    ax.set_xticks(h, [f"1/{M}" for M in Ms])

    ax = axes[1]
    for method, short in (("euler_implicito", "EI"), ("euler_explicito", "EE")):
        n, e_time, e_total, _ = temporal[method]
        color, marker = STYLE[method]["color"], STYLE[method]["marker"]
        ax.loglog(T_PDE / n, e_time, marker=marker, color=color, label=f"{short}, temporal")
        ax.loglog(T_PDE / n, e_total, marker=marker, color=color, ls="--", mfc="white", lw=1.2,
                  label=f"{short}, total")
    dt = T_PDE / temporal["euler_implicito"][0]
    ax.loglog(dt, 0.6 * temporal["euler_implicito"][1][0] * dt / dt[0], ls=":", color=INK_2,
              label="pendiente 1")
    ax.axhline(e_space[-1], color=INK, lw=1)
    ax.text(dt[0], e_space[-1] * 1.05, "error espacial, $M=80$", ha="right", fontsize=8.5)
    ax.set(xlabel=r"$\Delta t$", ylabel="Error", title="Temporal ($M=80$)")
    ax.set_xticks(dt, [par(1e3 * v) for v in dt])
    ax.set_xlabel(r"$\Delta t\ [\times 10^{-3}]$")

    ax = axes[2]
    for method in ("euler_implicito", "euler_explicito"):
        n, _, e_total, seconds = temporal[method]
        ax.loglog(1e3 * seconds, e_total, marker=STYLE[method]["marker"],
                  color=STYLE[method]["color"], label=METHOD_NAMES[method])
        for i in (0, -1):
            ax.annotate(f"$N={n[i]}$", (1e3 * seconds[i], e_total[i]), xytext=(5, 5),
                        textcoords="offset points", fontsize=8)
    ax.axhline(e_space[-1], color=INK, lw=1)
    ax.set(xlabel="Tiempo de cálculo (mediana) [ms]", ylabel="Error total",
           title="Error frente a coste ($M=80$)")
    axes[2].set_xticks([1, 2, 5], ["1", "2", "5"])
    for ax, ticks in zip(axes, ([1e-3, 2e-3, 5e-3, 1e-2], *[[1e-3, 2e-3, 5e-3]] * 2), strict=True):
        ax.minorticks_off()
        ax.set_yticks(ticks, [num(v, 1) for v in ticks])
        ax.legend(loc="best")
    save_figure(fig, "convergencia_coste")


# ---------------------------------------------------------------------------


def write_csv():
    with open(ROOT / "results.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for row in ROWS:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else ("" if v is None else v)
                             for k, v in row.items()})


def update_report():
    """Sustituye en el informe lo que hay entre <!-- tabla:X --> y <!-- /tabla:X -->."""
    text = REPORT.read_text(encoding="utf-8")

    def replace(match):
        name = match.group(1)
        content = (RES_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
        return f"<!-- tabla:{name} -->\n\n{content}\n\n<!-- /tabla:{name} -->"

    text, count = re.subn(r"<!-- tabla:(\w+) -->.*?<!-- /tabla:\1 -->", replace, text, flags=re.DOTALL)
    REPORT.write_text(text, encoding="utf-8")
    print(f"\n{REPORT.relative_to(ROOT)}: {count} tablas actualizadas")


def main():
    parser = argparse.ArgumentParser(description="Experimentos de la Actividad 2")
    parser.add_argument("--actualizar-informe", action="store_true",
                        help="copia las tablas generadas en el informe")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    stability_regions()
    ode_study()
    transport_study()
    modal_study()
    spectrum_study()
    spatial = spatial_study()
    temporal = temporal_study()
    algebraic_study()
    convergence_figure(spatial, temporal)
    write_csv()
    environment = (f"Python {platform.python_version()}, NumPy {np.__version__}, "
                   f"SciPy {scipy.__version__}, {platform.system()} {platform.release()}, "
                   f"{platform.processor()}")
    (RES_DIR / "entorno.md").write_text(environment + "\n", encoding="utf-8")
    print(f"\nEntorno: {environment}\nresults.csv: {len(ROWS)} filas")
    if args.actualizar_informe:
        update_report()


if __name__ == "__main__":
    main()
