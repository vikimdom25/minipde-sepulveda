"""Estudio de mecanismos para interfaces no alineadas con la malla.

    python examples/interface_alignment_study.py

Pregunta: con una malla uniforme, una interfaz entre materiales (salto de k y
de q) puede caer dentro de una celda. ¿Qué tratamiento de k_{i+1/2} y de Q_i
mantiene la precisión para cualquier N?

Mecanismos (las ecuaciones de las filas son siempre las mismas,
assemble_tridiagonal; solo cambian los coeficientes):

    M1   k(x_{i+1/2})                         Q: Gauss por semicelda
    M1q  k(x_{i+1/2})                         Q: integral partida en las interfaces
    M2   (k_i + k_{i+1}) / 2                  Q: Gauss por semicelda
    M3   2 k_i k_{i+1} / (k_i + k_{i+1})      Q: Gauss por semicelda
    M4   dx / ∫ dx/k (Gauss, sin interfaces)  Q: Gauss por semicelda
    M5   dx / ∫ dx/k (partida en interfaces)  Q: Gauss por semicelda
    M6   dx / ∫ dx/k (partida en interfaces)  Q: integral partida en las interfaces

M0 (alinear la malla) corresponde a M1 restringido a los N con interfaces en
nodos; aparece como los mínimos de M1 en la geometría A.

Experimentos:
  A. Geometría nominal (interfaces en 1,5 y 1,7 mm): N = 11..401 (todos).
  B. Geometría desalineada (1,537 y 1,713 mm): ningún N <= 401 alinea.
  C. Caso manufacturado (k suave): el mecanismo no debe empeorar el orden 2.
  D. Coste de calcular los coeficientes.
Referencia: solución analítica por capas (flujo lineal en cada capa).

Salidas: figures/alineacion_interfaces.png y results/alineacion_*.{csv,md,tex}.
Discusión y decisión: docs/actividad1_alineacion.md.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
from activity1_diffusion import (
    AQUA,
    BLUE,
    FIG_DIR,
    GRID,
    INK,
    INK_2,
    ORANGE,
    RES_DIR,
    manufactured_case,
    save_table,
)

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.linear_solvers import thomas
from minipde.mesh import uniform_grid
from minipde.models.diffusion_stationary import (
    assemble_tridiagonal,
    face_conductivity,
    integrate_source,
)
from minipde.verification import max_error

YELLOW = "#f2a600"  # 4.º color categórico de la paleta de referencia

# T_IN = 5 °C es la condición interior del primer planteamiento. Se mantiene
# porque este estudio compara mecanismos numéricos frente a la solución
# analítica del MISMO problema: la conclusión no depende de T_IN.
H_R, T_INF, T_IN, Q_FLUX = 500.0, -20.0, 5.0, 20e3
LEFT, RIGHT = DirichletBC(T_IN), RobinBC(h=H_R, u_inf=T_INF)
SWEEP = np.arange(11, 402)


@dataclass(frozen=True)
class Mechanism:
    label: str
    method: str
    split_k: bool
    split_q: bool
    description: str


MECHANISMS = (
    Mechanism("M1", "midpoint", False, False, "k en punto medio, Q Gauss"),
    Mechanism("M1q", "midpoint", False, True, "k en punto medio, Q partida"),
    Mechanism("M2", "arithmetic", False, False, "media aritmética nodal"),
    Mechanism("M3", "harmonic", False, False, "media armónica nodal"),
    Mechanism("M4", "harmonic_integral", False, False, "armónica integral sin partir"),
    Mechanism("M5", "harmonic_integral", True, False, "armónica integral partida, Q Gauss"),
    Mechanism("M6", "harmonic_integral", True, True, "armónica integral partida, Q partida"),
)


@dataclass(frozen=True)
class Geometry:
    name: str
    x1: float  # interfaz GFRP / calefactor [m]
    x2: float  # interfaz calefactor / escudo [m]
    length: float = 2.0e-3
    k: tuple[float, float, float] = (0.35, 0.30, 6.7)

    @property
    def q_vol(self) -> float:
        return Q_FLUX / (self.x2 - self.x1)

    @property
    def breakpoints(self) -> tuple[float, float]:
        return (self.x1, self.x2)

    def conductivity(self, x):
        x = np.asarray(x, dtype=float)
        return np.where(x < self.x1, self.k[0], np.where(x < self.x2, self.k[1], self.k[2]))

    def source(self, x):
        x = np.asarray(x, dtype=float)
        return np.where((x > self.x1) & (x < self.x2), self.q_vol, 0.0)

    def exact(self, x):
        """Solución analítica por capas: φ lineal en cada capa, φ0 por la condición Robin."""
        layers = ((0.0, self.x1, self.k[0], 0.0), (self.x1, self.x2, self.k[1], self.q_vol),
                  (self.x2, self.length, self.k[2], 0.0))

        def march(phi0, xe):
            ue, ua, pa = np.empty_like(xe), T_IN, phi0
            for a, b, kj, qj in layers:
                m = (xe >= a) & (xe <= b)
                s = xe[m] - a
                ue[m] = ua - (pa * s + 0.5 * qj * s**2) / kj
                ua -= (pa * (b - a) + 0.5 * qj * (b - a) ** 2) / kj
                pa += qj * (b - a)
            return ue, ua, pa

        def robin(phi0):
            _, ul, pl = march(phi0, np.empty(0))
            return pl - H_R * (ul - T_INF)

        r0, r1 = robin(0.0), robin(1.0)
        return march(-r0 / (r1 - r0), np.asarray(x, dtype=float))[0]


GEOMETRIES = (
    Geometry("A (nominal: 1,5 / 1,7 mm)", 1.5e-3, 1.7e-3),
    Geometry("B (desalineada: 1,537 / 1,713 mm)", 1.537e-3, 1.713e-3),
)


def solve(geom: Geometry, mech: Mechanism, n: int):
    x = uniform_grid(0.0, geom.length, n)
    dx = geom.length / (n - 1)
    w = face_conductivity(x, geom.conductivity, mech.method,
                          geom.breakpoints if mech.split_k else ()) / dx
    Q = integrate_source(x, geom.source, geom.breakpoints if mech.split_q else ())
    s = assemble_tridiagonal(w, Q, LEFT, RIGHT)
    return x, thomas(s.lower, s.diag, s.upper, s.rhs)


def aligned(geom: Geometry, n: int) -> bool:
    dx = geom.length / (n - 1)
    return all(abs(c / dx - round(c / dx)) < 1e-9 for c in geom.breakpoints)


def fitted_order(h, e) -> float:
    """Pendiente de mínimos cuadrados de log E frente a log h (excluye el redondeo)."""
    h, e = np.asarray(h), np.asarray(e)
    ok = e > 1e-9
    return float(np.polyfit(np.log(h[ok]), np.log(e[ok]), 1)[0]) if ok.sum() > 2 else float("nan")


def sweep_study():
    results = {}
    rows = []
    for geom in GEOMETRIES:
        phi_l_exact = H_R * (geom.exact(np.array([geom.length]))[0] - T_INF)
        is_aligned = np.array([aligned(geom, n) for n in SWEEP])
        h = geom.length / (SWEEP - 1)
        for mech in MECHANISMS:
            e_inf, e_flux = [], []
            for n in SWEEP:
                x, u = solve(geom, mech, n)
                e_inf.append(max_error(u, geom.exact(x)))
                e_flux.append(abs(H_R * (u[-1] - T_INF) - phi_l_exact) / Q_FLUX)
            e_inf, e_flux = np.array(e_inf), np.array(e_flux)
            results[(geom.name, mech.label)] = e_inf
            un = ~is_aligned
            i21, i161 = np.searchsorted(SWEEP, 21), np.searchsorted(SWEEP, 161)
            rows.append([
                geom.name[0], mech.label, mech.description,
                e_inf[i21], e_inf[i161],
                float(e_inf[un & (SWEEP >= 41)].max()),
                float(np.median(e_inf[un & (SWEEP >= 41)])),
                fitted_order(h[un], e_inf[un]),
                float(e_flux[un & (SWEEP >= 41)].max()),
            ])
    save_table(
        "alineacion_barrido",
        ["Geom.", "Mec.", "Descripción", "E∞ N=21 [°C]", "E∞ N=161 [°C]",
         "máx E∞ no alineados N≥41", "mediana E∞ no alineados N≥41", "pendiente ajustada",
         "máx error φ(L)/q'' no alineados"],
        rows,
        "Tabla A1. Barrido N = 11..401 en el caso anti-hielo (referencia: solución analítica por capas)",
    )
    return results


def manufactured_check():
    problem, exact = manufactured_case()
    rows = []
    for mech in MECHANISMS:
        if mech.split_k or mech.split_q or mech.label == "M1q":
            continue  # sin interfaces, M5 = M6 = M4 y M1q = M1
        h, e = [], []
        for n in (21, 41, 81, 161):
            x = uniform_grid(0.0, 1.0, n)
            w = face_conductivity(x, problem.conductivity, mech.method) / (1.0 / (n - 1))
            Q = integrate_source(x, problem.source)
            s = assemble_tridiagonal(w, Q, problem.left, problem.right)
            u = thomas(s.lower, s.diag, s.upper, s.rhs)
            h.append(1.0 / (n - 1))
            e.append(max_error(u, exact(x)))
        p = np.log(np.array(e[:-1]) / np.array(e[1:])) / np.log(2.0)
        rows.append([mech.label, mech.description, e[0], e[-1], float(p[-1])])
    save_table(
        "alineacion_manufacturado",
        ["Mec.", "Descripción", "E∞ N=21", "E∞ N=161", "p (81→161)"],
        rows,
        "Tabla A2. Caso manufacturado (k suave, sin interfaces): orden con cada mecanismo",
    )


def cost_study():
    geom = GEOMETRIES[1]
    rows = []
    for mech in MECHANISMS:
        times = []
        for n in (161, 100_001):
            x = uniform_grid(0.0, geom.length, n)
            reps = 50 if n < 1000 else 3
            t0 = time.perf_counter()
            for _ in range(reps):
                face_conductivity(x, geom.conductivity, mech.method,
                                  geom.breakpoints if mech.split_k else ())
                integrate_source(x, geom.source, geom.breakpoints if mech.split_q else ())
            times.append((time.perf_counter() - t0) / reps * 1e3)
        rows.append([mech.label, mech.description, times[0], times[1]])
    save_table(
        "alineacion_coste",
        ["Mec.", "Descripción", "t coeficientes N=161 [ms]", "t coeficientes N=100001 [ms]"],
        rows,
        "Tabla A3. Coste de calcular k_{i+1/2} y Q_i (sin resolver el sistema)",
    )


def plot(results):
    shown = (("M1", BLUE), ("M3", ORANGE), ("M4", AQUA), ("M6", YELLOW))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, geom in zip(axes, GEOMETRIES):
        h = geom.length / (SWEEP - 1) * 1e3
        for label, color in shown:
            e = np.maximum(results[(geom.name, label)], 1e-13)
            ax.loglog(h, e, color=color, lw=1.1, label=label)
        ax.loglog(h, 1.0 * (h / h[0]), ":", color=INK_2, lw=0.9, label="pendiente 1")
        ax.loglog(h, 2e-1 * (h / h[0]) ** 2, "--", color=INK_2, lw=0.9, label="pendiente 2")
        ax.set_title(f"Geometría {geom.name}", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("h = Δx [mm]")
        ax.set_ylim(1e-13, 10)
        ax.grid(True, which="minor", color=GRID, lw=0.4)
    axes[0].set_ylabel("Error L∞ nodal [°C]")
    axes[1].legend(loc="lower right", title="Mecanismo", title_fontsize=9, ncol=2)
    axes[0].annotate("N con interfaces en nodos\n(alineados): M1 exacto", (0.1, 1e-11),
                     xytext=(0.03, 1e-7), fontsize=8, color=INK_2, ha="center",
                     arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7})
    fig.suptitle("Error frente a h, N = 11…401 (todos los enteros); valores < 1e-13 recortados",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "alineacion_interfaces.png")
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    FIG_DIR.mkdir(exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    results = sweep_study()
    manufactured_check()
    cost_study()
    plot(results)


if __name__ == "__main__":
    main()
