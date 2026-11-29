"""Tests de la Actividad 1: difusión estacionaria con conductividad variable.

Problema:  -(k u')' = q  en (0, L),  u(0) = u0,  -k(L) u'(L) = h_R [u(L) - u_inf].

Discretización de referencia: docs/actividad1_discretizacion.md.

Organización:
  1. Validación de datos (condiciones de contorno, problema, malla).
  2. Componentes: conductividad en caras, integración de la fuente, norma L2.
  3. Ensamblaje: estructura de la matriz tridiagonal y lado derecho.
  4. Condiciones de contorno: Dirichlet exacta y Robin con media celda.
  5. Casos de referencia: manufacturado (orden 2), k(x) = k0 (1 + beta x)
     (solución logarítmica) y pared compuesta de Incropera (caso de libro).
  6. Resolución lineal, residuo y balance global.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from minipde.boundary_conditions import DirichletBC, RobinBC
from minipde.models.diffusion_stationary import (
    DEFAULT_INTERFACE,
    StationaryDiffusionProblem,
    assemble_diffusion_1d,
    balance_defect,
    boundary_fluxes,
    face_conductivity,
    integrate_source,
    solve_diffusion_1d,
)
from minipde.verification import l2_error, max_error, observed_order

INTERFACES = ["midpoint", "arithmetic", "harmonic", "harmonic_integral"]
REFINEMENT = [21, 41, 81, 161]


# ---------------------------------------------------------------------------
# Problemas de prueba
# ---------------------------------------------------------------------------

A_MMS = 3.0 * np.pi / 4.0


def manufactured_problem():
    """Caso manufacturado: k = 1 + x^2, u = 1 + sin(a x), a = 3*pi/4, h_R = 2."""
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
        left=DirichletBC(1.0),
        right=RobinBC(h=h_r, u_inf=u_inf),
    )
    flux_exact = (-k(0.0) * a, -k(1.0) * a * np.cos(a))  # phi = -k u' en x=0 y x=L
    return problem, exact, flux_exact


def incropera_wall():
    """Pared compuesta con generación (Bergman et al., Fundamentals of Heat and
    Mass Transfer; ejemplo resuelto de pared compuesta con generación, cap. 3;
    también caso de verificación ANSYS Fluent VMFL059).

    Material A: 0 < x < 50 mm, k = 75 W/(m K), q = 1.5e6 W/m^3, cara x=0 adiabática.
    Material B: 50 < x < 70 mm, k = 150 W/(m K), sin generación.
    Convección en x=L: h = 1000 W/(m^2 K), T_inf = 30 °C.
    Solución de libro: T(0) = 140 °C, T(50 mm) = 115 °C, T(L) = 105 °C.

    Nuestro solver impone Dirichlet en x=0, así que se usa T(0) = 140 °C como
    dato y se comprueba que el flujo resultante en x=0 es nulo (adiabático).
    """
    la, lb = 0.050, 0.020

    def k(x):
        return np.where(x < la, 75.0, 150.0)

    def q(x):
        return np.where(x < la, 1.5e6, 0.0)

    problem = StationaryDiffusionProblem(
        length=la + lb,
        conductivity=k,
        source=q,
        left=DirichletBC(140.0),
        right=RobinBC(h=1000.0, u_inf=30.0),
    )
    return problem


def anti_icing_problem():
    """Caso físico: laminado GFRP / calefactor / escudo Ti-6Al-4V (°C, m)."""

    def k(x):
        return np.where(x < 1.5e-3, 0.35, np.where(x < 1.7e-3, 0.30, 6.7))

    def q(x):
        return np.where((x > 1.5e-3) & (x < 1.7e-3), 1.0e8, 0.0)

    return StationaryDiffusionProblem(
        length=2.0e-3,
        conductivity=k,
        source=q,
        left=DirichletBC(5.0),
        right=RobinBC(h=500.0, u_inf=-20.0),
    )


# ---------------------------------------------------------------------------
# 1. Validación de datos
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0.0, -1.0, np.nan, np.inf])
def test_robin_rejects_non_positive_or_non_finite_h(h):
    with pytest.raises(ValueError):
        RobinBC(h=h, u_inf=0.0)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_boundary_values_must_be_finite(value):
    with pytest.raises(ValueError):
        DirichletBC(value)
    with pytest.raises(ValueError):
        RobinBC(h=1.0, u_inf=value)


@pytest.mark.parametrize("length", [0.0, -1.0, np.nan])
def test_problem_rejects_invalid_length(length):
    with pytest.raises(ValueError):
        StationaryDiffusionProblem(
            length=length,
            conductivity=lambda x: np.ones_like(x),
            source=lambda x: np.zeros_like(x),
            left=DirichletBC(0.0),
            right=RobinBC(h=1.0, u_inf=0.0),
        )


def test_problem_requires_dirichlet_left_and_robin_right():
    with pytest.raises(TypeError):
        StationaryDiffusionProblem(
            length=1.0,
            conductivity=lambda x: np.ones_like(x),
            source=lambda x: np.zeros_like(x),
            left=RobinBC(h=1.0, u_inf=0.0),
            right=DirichletBC(0.0),
        )


def test_assembly_rejects_non_positive_conductivity():
    problem = StationaryDiffusionProblem(
        length=1.0,
        conductivity=lambda x: 1.0 - 2.0 * x,  # se anula en x = 0.5
        source=lambda x: np.zeros_like(x),
        left=DirichletBC(0.0),
        right=RobinBC(h=1.0, u_inf=0.0),
    )
    with pytest.raises(ValueError):
        assemble_diffusion_1d(problem, np.linspace(0.0, 1.0, 11))


def test_assembly_rejects_grid_not_matching_domain():
    problem, _, _ = manufactured_problem()
    with pytest.raises(ValueError):
        assemble_diffusion_1d(problem, np.linspace(0.0, 0.9, 11))  # no termina en L
    with pytest.raises(ValueError):
        assemble_diffusion_1d(problem, np.linspace(0.0, 1.0, 2))  # demasiado pocos nodos


def test_unknown_interface_method_raises():
    x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError):
        face_conductivity(x, lambda s: np.ones_like(s), method="geometric")


# ---------------------------------------------------------------------------
# 1b. Datos del caso manufacturado (comprobación independiente de q y u_inf)
# ---------------------------------------------------------------------------


def _example_manufactured_problem():
    """Caso manufacturado del script que genera las tablas del informe."""
    path = Path(__file__).resolve().parents[1] / "examples" / "activity1_diffusion.py"
    spec = importlib.util.spec_from_file_location("activity1_diffusion", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)  # dataclasses lo busca en sys.modules
    spec.loader.exec_module(sys.modules[spec.name])
    return sys.modules[spec.name].manufactured_case()[0]


@pytest.mark.parametrize(
    "get_problem",
    [lambda: manufactured_problem()[0], _example_manufactured_problem],
    ids=["tests", "examples/activity1_diffusion"],
)
def test_manufactured_source_and_robin_data(get_problem):
    """q = -(k u')' y u_inf = u(1) + k(1) u'(1) / h_R, comprobados sin usar la fórmula de q.

    -(k u')' se evalúa con diferencias centradas de 6.º orden sobre F = k u'
    (u' = a cos(a x) es inmediata); su error es ~ d^6 F^(7) ~ 1e-12. Así se
    verifica la función q(x) que usa el código, no solo su expresión escrita.
    También se comprueba con SymPy fuera del repositorio:
    q_sympy - q_informe = 0 y u_inf = 1 + sqrt(2)/2 - 3 sqrt(2) pi / 8.
    """
    problem = get_problem()
    a = A_MMS
    k = problem.conductivity

    def flux(s):  # F = k u'
        return k(s) * a * np.cos(a * s)

    x = np.linspace(0.0, 1.0, 101)
    d = 1e-3
    dF = (-flux(x - 3 * d) + 9 * flux(x - 2 * d) - 45 * flux(x - d)
          + 45 * flux(x + d) - 9 * flux(x + 2 * d) + flux(x + 3 * d)) / (60 * d)
    np.testing.assert_allclose(problem.source(x), -dF, rtol=0, atol=1e-9)

    # Forma cerrada de u_inf (h_R = 2, u = 1 + sin(a x), k(1) = 2).
    u_inf = 1.0 + np.sqrt(2.0) / 2.0 - 3.0 * np.sqrt(2.0) * np.pi / 8.0
    assert problem.right.h == 2.0
    assert problem.right.u_inf == pytest.approx(u_inf, rel=1e-14)
    assert problem.right.u_inf == pytest.approx(0.0410256793772, abs=1e-12)
    assert problem.left.value == pytest.approx(1.0)  # u(0) = 1


# ---------------------------------------------------------------------------
# 2. Componentes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", INTERFACES)
def test_face_conductivity_constant_k(method):
    x = np.linspace(0.0, 2.0, 9)
    kf = face_conductivity(x, lambda s: 3.0 * np.ones_like(s), method=method)
    assert kf.shape == (x.size - 1,)
    np.testing.assert_allclose(kf, 3.0)


def test_face_conductivity_arithmetic_equals_midpoint_for_linear_k():
    x = np.linspace(0.0, 1.0, 11)
    k = lambda s: 1.0 + 4.0 * s
    np.testing.assert_allclose(
        face_conductivity(x, k, method="arithmetic"),
        face_conductivity(x, k, method="midpoint"),
        rtol=1e-14,
    )


def test_face_conductivity_harmonic_and_midpoint_on_jump():
    # Nodos 0, 1, 2; k = 1 a la izquierda de 0.5 y 3 a la derecha.
    x = np.array([0.0, 1.0, 2.0])
    k = lambda s: np.where(s < 0.5, 1.0, 3.0)
    np.testing.assert_allclose(face_conductivity(x, k, "harmonic"), [1.5, 3.0])
    np.testing.assert_allclose(face_conductivity(x, k, "arithmetic"), [2.0, 3.0])
    np.testing.assert_allclose(face_conductivity(x, k, "midpoint"), [3.0, 3.0])


def test_integrate_source_constant():
    x = np.linspace(0.0, 2.0, 5)  # dx = 0.5
    Q = integrate_source(x, lambda s: 4.0 * np.ones_like(s))
    np.testing.assert_allclose(Q, 4.0 * np.array([0.25, 0.5, 0.5, 0.5, 0.25]))


def test_integrate_source_polynomial_total_is_exact():
    x = np.linspace(0.0, 1.0, 7)
    Q = integrate_source(x, lambda s: s**3)
    assert Q.sum() == pytest.approx(0.25, rel=1e-14)


def test_integrate_source_discontinuity_at_node_is_exact():
    # Fuente unitaria solo en (0.5, 1]: el nodo de la interfaz recibe media celda.
    x = np.linspace(0.0, 1.0, 5)  # dx = 0.25, interfaz en el nodo 2
    Q = integrate_source(x, lambda s: np.where(s > 0.5, 1.0, 0.0))
    np.testing.assert_allclose(Q, [0.0, 0.0, 0.125, 0.25, 0.125], atol=1e-15)
    assert Q.sum() == pytest.approx(0.5)


def test_l2_error_uses_trapezoidal_weights():
    x = np.linspace(0.0, 2.0, 11)
    e = l2_error(x, np.full_like(x, 0.1), np.zeros_like(x))
    assert e == pytest.approx(0.1 * np.sqrt(2.0), rel=1e-14)


# ---------------------------------------------------------------------------
# 3. Ensamblaje
# ---------------------------------------------------------------------------


def test_assembly_structure_constant_k():
    """k = 2, q = 1, N = 5 en [0, 1]: dx = 0.25, w = k/dx = 8."""
    problem = StationaryDiffusionProblem(
        length=1.0,
        conductivity=lambda x: 2.0 * np.ones_like(x),
        source=lambda x: np.ones_like(x),
        left=DirichletBC(3.0),
        right=RobinBC(h=5.0, u_inf=-1.0),
    )
    x = np.linspace(0.0, 1.0, 5)
    s = assemble_diffusion_1d(problem, x)
    w, dx = 8.0, 0.25

    # Fila 0: Dirichlet escalada por w_{1/2}.
    assert s.diag[0] == pytest.approx(w)
    assert s.upper[0] == 0.0
    assert s.rhs[0] == pytest.approx(w * 3.0)
    # Filas interiores: (-w, 2w, -w) y Q_i = q dx.
    np.testing.assert_allclose(s.lower[:-1], -w)
    np.testing.assert_allclose(s.diag[1:-1], 2.0 * w)
    np.testing.assert_allclose(s.upper[1:], -w)
    np.testing.assert_allclose(s.rhs[1:-1], dx)
    # Fila de Robin: media celda.
    assert s.lower[-1] == pytest.approx(-w)
    assert s.diag[-1] == pytest.approx(w + 5.0)
    assert s.rhs[-1] == pytest.approx(5.0 * (-1.0) + dx / 2.0)


def test_assembly_is_symmetric_except_dirichlet_row():
    problem, _, _ = manufactured_problem()
    s = assemble_diffusion_1d(problem, np.linspace(0.0, 1.0, 21))
    A = s.to_sparse().toarray()
    np.testing.assert_allclose(A[1:, 1:], A[1:, 1:].T, rtol=0, atol=1e-12)


def test_assembly_is_diagonally_dominant():
    s = assemble_diffusion_1d(anti_icing_problem(), np.linspace(0.0, 2.0e-3, 41))
    off = np.zeros_like(s.diag)
    off[:-1] += np.abs(s.upper)
    off[1:] += np.abs(s.lower)
    assert np.all(s.diag > 0)
    assert np.all(s.diag >= off - 1e-12 * s.diag)
    assert s.diag[-1] > off[-1]  # estricta en la fila de Robin (h_R > 0)


def test_sparse_matrix_matches_matvec():
    problem, _, _ = manufactured_problem()
    s = assemble_diffusion_1d(problem, np.linspace(0.0, 1.0, 11))
    v = np.random.default_rng(0).standard_normal(11)
    np.testing.assert_allclose(s.to_sparse() @ v, s.matvec(v), rtol=1e-14)


# ---------------------------------------------------------------------------
# 4. Condiciones de contorno
# ---------------------------------------------------------------------------


def test_dirichlet_value_is_imposed_exactly():
    problem, _, _ = manufactured_problem()
    sol = solve_diffusion_1d(problem, 21)
    assert sol.u[0] == pytest.approx(1.0, abs=1e-14)


def test_robin_linear_solution_is_exact():
    """k = 2, q = 0: u lineal. phi = h (u0 - u_inf) / (1 + h L / k)."""
    k, h, u0, u_inf, L = 2.0, 4.0, 1.0, 0.0, 1.0
    problem = StationaryDiffusionProblem(
        length=L,
        conductivity=lambda x: k * np.ones_like(x),
        source=lambda x: np.zeros_like(x),
        left=DirichletBC(u0),
        right=RobinBC(h=h, u_inf=u_inf),
    )
    phi = h * (u0 - u_inf) / (1.0 + h * L / k)
    sol = solve_diffusion_1d(problem, 11)
    np.testing.assert_allclose(sol.u, u0 - phi * sol.x / k, atol=1e-13)


def test_robin_half_cell_with_source_quadratic_is_exact():
    """k = 1, q = 2: u = 1 + x - x^2, u'(1) = -1, h = 2 -> u_inf = 0.5.

    Exacto en los nodos solo si la fila de Robin incluye la fuente de la media
    celda (Q_M = q dx / 2); con diferencia hacia atrás sin Q_M el test falla.
    """
    problem = StationaryDiffusionProblem(
        length=1.0,
        conductivity=lambda x: np.ones_like(x),
        source=lambda x: 2.0 * np.ones_like(x),
        left=DirichletBC(1.0),
        right=RobinBC(h=2.0, u_inf=0.5),
    )
    sol = solve_diffusion_1d(problem, 6)
    np.testing.assert_allclose(sol.u, 1.0 + sol.x - sol.x**2, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. Casos de referencia
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("interface", INTERFACES)
def test_manufactured_solution_second_order(interface):
    problem, exact, _ = manufactured_problem()
    h, e_inf, e_l2 = [], [], []
    for n in REFINEMENT:
        sol = solve_diffusion_1d(problem, n, interface=interface)
        ue = exact(sol.x)
        h.append(sol.x[1] - sol.x[0])
        e_inf.append(max_error(sol.u, ue))
        e_l2.append(l2_error(sol.x, sol.u, ue))
    p_inf = observed_order(h, e_inf)
    p_l2 = observed_order(h, e_l2)
    assert np.all(np.abs(p_inf - 2.0) < 0.1), p_inf
    assert np.all(np.abs(p_l2 - 2.0) < 0.1), p_l2


def test_manufactured_boundary_fluxes_second_order():
    problem, _, (phi0_exact, phiL_exact) = manufactured_problem()
    h, e0, eL = [], [], []
    for n in REFINEMENT:
        sol = solve_diffusion_1d(problem, n)
        phi0, phiL = boundary_fluxes(sol)
        h.append(sol.x[1] - sol.x[0])
        e0.append(abs(phi0 - phi0_exact))
        eL.append(abs(phiL - phiL_exact))
    assert np.all(observed_order(h, e0) > 1.8)
    assert np.all(observed_order(h, eL) > 1.8)


def test_log_conductivity_reference_solution():
    """k = k0 (1 + beta x), q = 0: flujo constante y u logarítmica.

    u(x) = u0 - phi / (k0 beta) ln(1 + beta x),
    phi  = h (u0 - u_inf) / (1 + h ln(1 + beta L) / (k0 beta)).
    """
    k0, beta, h, u0, u_inf, L = 1.0, 2.0, 3.0, 1.0, 0.0, 1.0
    phi = h * (u0 - u_inf) / (1.0 + h * np.log(1.0 + beta * L) / (k0 * beta))
    problem = StationaryDiffusionProblem(
        length=L,
        conductivity=lambda x: k0 * (1.0 + beta * x),
        source=lambda x: np.zeros_like(x),
        left=DirichletBC(u0),
        right=RobinBC(h=h, u_inf=u_inf),
    )
    def errors(interface):
        h_list, err = [], []
        for n in REFINEMENT:
            sol = solve_diffusion_1d(problem, n, interface=interface)
            ue = u0 - phi / (k0 * beta) * np.log(1.0 + beta * sol.x)
            h_list.append(sol.x[1] - sol.x[0])
            err.append(max_error(sol.u, ue))
        return h_list, np.array(err)

    # k en el punto medio: orden 2.
    h_list, err = errors("midpoint")
    assert np.all(np.abs(observed_order(h_list, err) - 2.0) < 0.1)
    # Media armónica integral: con q = 0 el flujo es constante y
    # phi = -(u_{i+1} - u_i) / ∫ dx/k es exacto -> esquema exacto en los nodos
    # para cualquier k(x) (salvo la cuadratura de 1/k).
    _, err = errors("harmonic_integral")
    assert np.all(err < 1e-12)


@pytest.mark.parametrize("n", [15, 57])  # dx = 5 mm y 1.25 mm: la interfaz cae en un nodo
def test_incropera_composite_wall(n):
    sol = solve_diffusion_1d(incropera_wall(), n)
    i_interface = round(0.050 / (sol.x[1] - sol.x[0]))
    assert sol.u[i_interface] == pytest.approx(115.0, abs=1e-9)
    assert sol.u[-1] == pytest.approx(105.0, abs=1e-9)
    phi0, phiL = boundary_fluxes(sol)
    assert abs(phi0) < 1e-8 * 75_000.0  # cara adiabática
    assert phiL == pytest.approx(75_000.0, rel=1e-12)  # q L_A = 1.5e6 * 0.05


def test_anti_icing_midpoint_is_nodally_exact():
    """Con interfaces en nodos y k en el punto medio, el esquema es exacto en
    los nodos: la malla gruesa y la fina coinciden en los nodos comunes."""
    problem = anti_icing_problem()
    coarse = solve_diffusion_1d(problem, 21, interface="midpoint")
    fine = solve_diffusion_1d(problem, 161, interface="midpoint")
    np.testing.assert_allclose(fine.u[::8], coarse.u, rtol=0, atol=1e-8)


# ---------------------------------------------------------------------------
# 6. Resolución lineal, residuo y balance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("make_problem", [lambda: manufactured_problem()[0], anti_icing_problem])
def test_thomas_matches_scipy(make_problem):
    problem = make_problem()
    a = solve_diffusion_1d(problem, 81, solver="thomas")
    b = solve_diffusion_1d(problem, 81, solver="scipy")
    scale = np.max(np.abs(b.u))
    np.testing.assert_allclose(a.u, b.u, rtol=0, atol=1e-12 * scale)


def test_unknown_solver_raises():
    problem, _, _ = manufactured_problem()
    with pytest.raises(ValueError):
        solve_diffusion_1d(problem, 21, solver="magic")


@pytest.mark.parametrize("make_problem", [lambda: manufactured_problem()[0], anti_icing_problem])
def test_algebraic_residual_is_small(make_problem):
    sol = solve_diffusion_1d(make_problem(), 161)
    r = sol.system.rhs - sol.system.matvec(sol.u)
    assert np.linalg.norm(r) <= 1e-12 * np.linalg.norm(sol.system.rhs)


@pytest.mark.parametrize("make_problem", [lambda: manufactured_problem()[0], anti_icing_problem])
def test_global_balance_defect_is_round_off(make_problem):
    sol = solve_diffusion_1d(make_problem(), 161)
    assert balance_defect(sol) < 1e-10


def test_anti_icing_energy_split():
    """Toda la potencia del calefactor (20 kW/m^2) sale por las dos caras."""
    sol = solve_diffusion_1d(anti_icing_problem(), 81)
    phi0, phiL = boundary_fluxes(sol)
    generated = 1.0e8 * 0.2e-3
    assert phiL - phi0 == pytest.approx(generated, rel=1e-10)
    assert phiL > 0.0 and phi0 < 0.0  # sale al aire y hacia el interior


# ---------------------------------------------------------------------------
# 7. Interfaces no alineadas con la malla (docs/actividad1_alineacion.md)
# ---------------------------------------------------------------------------


def incropera_wall_with(breakpoints):
    """Pared de Incropera; solución exacta: 140 - 1e4 x^2 en A, lineal en B."""
    return StationaryDiffusionProblem(
        length=0.070,
        conductivity=lambda x: np.where(x < 0.050, 75.0, 150.0),
        source=lambda x: np.where(x < 0.050, 1.5e6, 0.0),
        left=DirichletBC(140.0),
        right=RobinBC(h=1000.0, u_inf=30.0),
        breakpoints=breakpoints,
    )


def incropera_exact(x):
    return np.where(x <= 0.050, 140.0 - 1.0e4 * x**2, 115.0 - 500.0 * (x - 0.050))


# N-1 nunca múltiplo de 7: la interfaz (x = 50 mm = 5/7 L) cae siempre dentro de una celda.
UNALIGNED_N = [n for n in range(10, 201) if (n - 1) % 7 != 0]


def fitted_slope(problem, interface=DEFAULT_INTERFACE):
    """Pendiente de mínimos cuadrados de log E∞ frente a log h sobre UNALIGNED_N.

    Con interfaces dentro de celdas, el orden entre dos mallas oscila porque la
    posición relativa de la interfaz cambia; la pendiente ajustada no.
    """
    h, e = [], []
    for n in UNALIGNED_N:
        sol = solve_diffusion_1d(problem, n, interface=interface)
        h.append(problem.length / (n - 1))
        e.append(max_error(sol.u, incropera_exact(sol.x)))
    h, e = np.array(h), np.array(e)
    return np.polyfit(np.log(h), np.log(e), 1)[0], e / h**2


def test_default_interface_is_harmonic_integral():
    assert DEFAULT_INTERFACE == "harmonic_integral"


@pytest.mark.parametrize("bp", [(-0.1,), (1.0,), (0.6, 0.4), (0.3, 0.3), (np.nan,)])
def test_breakpoints_must_be_increasing_and_inside_domain(bp):
    with pytest.raises(ValueError):
        StationaryDiffusionProblem(
            length=1.0,
            conductivity=lambda x: np.ones_like(x),
            source=lambda x: np.zeros_like(x),
            left=DirichletBC(0.0),
            right=RobinBC(h=1.0, u_inf=0.0),
            breakpoints=bp,
        )


def test_harmonic_integral_is_series_resistance():
    # Celda [0, 1] con k = 1 en [0, 0.25) y k = 3 después: R = 0.25/1 + 0.75/3 = 0.5.
    x = np.array([0.0, 1.0, 2.0])
    k = lambda s: np.where(s < 0.25, 1.0, 3.0)
    np.testing.assert_allclose(
        face_conductivity(x, k, "harmonic_integral", breakpoints=(0.25,)), [2.0, 3.0]
    )
    # Sin declarar la interfaz, Gauss no integra el salto exactamente.
    assert face_conductivity(x, k, "harmonic_integral")[0] != pytest.approx(2.0, rel=1e-6)


def test_integrate_source_breakpoint_inside_half_cell_is_exact():
    x = np.linspace(0.0, 1.0, 5)  # semiceldas de 0.125; la interfaz 0.6 cae en [0.5, 0.625]
    Q = integrate_source(x, lambda s: np.where(s > 0.6, 1.0, 0.0), breakpoints=(0.6,))
    np.testing.assert_allclose(Q, [0.0, 0.0, 0.025, 0.25, 0.125], atol=1e-15)


def test_unaligned_interface_second_order_with_breakpoints():
    slope, c = fitted_slope(incropera_wall_with((0.050,)))
    assert slope == pytest.approx(2.0, abs=0.1)
    assert c.max() < 2.0e3  # E <= C h^2 con C acotada para toda posición de la interfaz


def test_unaligned_interface_first_order_without_breakpoints():
    slope, _ = fitted_slope(incropera_wall_with(()))
    assert slope < 1.3  # motivo para declarar las interfaces


def test_aligned_interface_still_exact_with_default_method():
    sol = solve_diffusion_1d(incropera_wall_with((0.050,)), 15)  # interfaz en el nodo 10
    np.testing.assert_allclose(sol.u, incropera_exact(sol.x), atol=1e-9)
