"""Actividad 2, pasos 1 y 2: funciones de estabilidad e integradores temporales."""

import math
import warnings

import numpy as np
import pytest

from minipde.time_integration import (
    STABILITY_FUNCTIONS,
    ImplicitEulerSystem,
    explicit_euler,
    heun,
    implicit_euler_scalar,
    integrate,
    rk4,
    stability_explicit_euler,
    stability_heun,
    stability_implicit_euler,
    stability_rk4,
    step_count,
)
from minipde.verification import observed_order

TOL = 1e-12


def linear_step(method, lam):
    """Paso de ``method`` para y' = λy."""

    def f(t, y):
        return lam * y

    return {
        "euler_explicito": lambda: explicit_euler(f),
        "euler_implicito": lambda: implicit_euler_scalar(lam),
        "heun": lambda: heun(f),
        "rk4": lambda: rk4(f),
    }[method]()


# --- Funciones de estabilidad ------------------------------------------------


@pytest.mark.parametrize("method", STABILITY_FUNCTIONS)
def test_stability_function_is_one_at_zero(method):
    assert STABILITY_FUNCTIONS[method](0.0) == pytest.approx(1.0, abs=TOL)


def test_euler_values_at_minus_one():
    assert stability_explicit_euler(-1.0) == pytest.approx(0.0, abs=TOL)
    assert stability_implicit_euler(-1.0) == pytest.approx(0.5, abs=TOL)


@pytest.mark.parametrize("method", STABILITY_FUNCTIONS)
def test_stability_function_accepts_scalars_and_complex_arrays(method):
    R = STABILITY_FUNCTIONS[method]
    z = np.array([[-1.0 + 2.0j, 0.5j], [-3.0, 0.3 - 0.1j]])
    values = R(z)
    assert values.shape == z.shape
    assert np.iscomplexobj(values)
    assert np.ndim(R(-1.0)) == 0 and np.ndim(R(-1)) == 0
    for index in np.ndindex(z.shape):
        assert values[index] == pytest.approx(R(complex(z[index])), abs=TOL)


@pytest.mark.parametrize("method", STABILITY_FUNCTIONS)
@pytest.mark.parametrize("z", [-0.5, -2.7, 0.3 + 1.2j, -1.5 - 2.0j])
def test_one_step_multiplies_by_stability_function(method, z):
    """El código del integrador y la R(z) deducida a mano deben coincidir."""
    dt = 0.1
    y0 = 1.7 - 0.4j
    y1 = linear_step(method, z / dt)(0.0, y0, dt)
    assert y1 == pytest.approx(STABILITY_FUNCTIONS[method](z) * y0, abs=TOL)


@pytest.mark.parametrize(
    ("method", "order"),
    [("euler_explicito", 1), ("euler_implicito", 1), ("heun", 2), ("rk4", 4)],
)
def test_stability_function_matches_exponential_up_to_its_order(method, order):
    """R(z) - e^z = O(z^{p+1})."""
    z = np.array([0.08, 0.04, 0.02]) * np.exp(0.7j)
    error = np.abs(STABILITY_FUNCTIONS[method](z) - np.exp(z))
    assert observed_order(np.abs(z), error) == pytest.approx([order + 1] * 2, abs=0.1)


def test_implicit_euler_pole():
    """En z = 1, |R| = inf (sin nan ni avisos) y el paso no tiene solución."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isinf(stability_implicit_euler(1.0))
        assert np.isinf(stability_implicit_euler(1.0 + 0.0j))
        values = stability_implicit_euler(np.array([1.0, -1.0, 2.0]))
    assert np.isinf(values[0])
    assert values[1:] == pytest.approx([0.5, -1.0], abs=TOL)
    with pytest.raises(np.linalg.LinAlgError):
        implicit_euler_scalar(2.0)(0.0, 1.0, 0.5)
    with pytest.raises(np.linalg.LinAlgError):
        ImplicitEulerSystem(np.diag([2.0, -1.0]))(0.0, np.ones(2), 0.5)


def test_real_stability_limits():
    """Límites en el eje real: -2 (EE y Heun) y -2,7853 (RK4); EI no tiene."""
    eps = 1e-6
    for R, limit in [
        (stability_explicit_euler, -2.0),
        (stability_heun, -2.0),
        (stability_rk4, -2.785293563405),
    ]:
        assert abs(R(limit)) == pytest.approx(1.0, abs=1e-11)
        assert abs(R(limit + eps)) < 1.0 < abs(R(limit - eps))
    assert np.all(np.abs(stability_implicit_euler(-np.logspace(-6, 8, 50))) < 1.0)


def test_implicit_euler_is_a_stable_and_explicit_methods_are_not():
    rng = np.random.default_rng(20270101)
    z = -rng.uniform(0, 50, 2000) + 1j * rng.uniform(-50, 50, 2000)
    assert np.all(np.abs(stability_implicit_euler(z)) <= 1.0 + TOL)
    for R in (stability_explicit_euler, stability_heun, stability_rk4):
        assert np.any(np.abs(R(z)) > 1.0)


def test_imaginary_axis():
    """Solo RK4 incluye un tramo del eje imaginario: |y| <= 2·sqrt(2)."""
    y = np.linspace(0.05, 2.8, 50)
    assert np.all(np.abs(stability_explicit_euler(1j * y)) > 1.0)
    assert np.all(np.abs(stability_heun(1j * y)) > 1.0)
    assert np.all(np.abs(stability_rk4(1j * y)) <= 1.0)
    assert abs(stability_rk4(1j * 2.0 * math.sqrt(2.0))) == pytest.approx(1.0, abs=TOL)


# --- Número de pasos y validación --------------------------------------------


@pytest.mark.parametrize(
    ("t_final", "dt_nominal", "n"),
    [(2.0, 0.05, 40), (2.0, 0.30, 7), (0.2, 0.005, 40), (0.2, 0.0075, 27), (1.0, 3.0, 1)],
)
def test_step_count_reaches_final_time(t_final, dt_nominal, n):
    steps, dt = step_count(t_final, dt_nominal)
    assert steps == n
    assert dt <= dt_nominal * (1 + TOL)
    assert steps * dt == pytest.approx(t_final, abs=TOL)


def test_step_count_ignores_roundoff_in_the_ratio():
    assert 0.3 / 0.1 != 3.0  # 2,9999999999999996
    assert step_count(0.3, 0.1)[0] == 3
    assert step_count(1.0, (1.0 - 1e-15) / 49.0)[0] == 49


@pytest.mark.parametrize("dt", [0.0, -0.1, math.nan, math.inf])
def test_non_positive_time_steps_are_rejected(dt):
    for method in STABILITY_FUNCTIONS:
        with pytest.raises(ValueError):
            linear_step(method, -1.0)(0.0, 1.0, dt)
    with pytest.raises(ValueError):
        ImplicitEulerSystem(-np.eye(2))(0.0, np.ones(2), dt)
    with pytest.raises(ValueError):
        step_count(1.0, dt)
    with pytest.raises(ValueError):
        integrate(linear_step("heun", -1.0), 1.0, dt, 10)


def test_invalid_number_of_steps_is_rejected():
    step = linear_step("rk4", -1.0)
    for n in (0, -3):
        with pytest.raises(ValueError):
            integrate(step, 1.0, 1.0, n)
    for n in (2.5, True):
        with pytest.raises(TypeError):
            integrate(step, 1.0, 1.0, n)


# --- Integración completa ----------------------------------------------------


@pytest.mark.parametrize("method", STABILITY_FUNCTIONS)
def test_trajectory_is_a_power_of_r(method):
    lam, t_final, n = -10.0, 2.0, 40
    result = integrate(linear_step(method, lam), 1.0, t_final, n)
    R = STABILITY_FUNCTIONS[method](lam * result.dt)
    assert result.t[0] == 0.0 and result.t[-1] == t_final
    assert result.y == pytest.approx(R ** np.arange(n + 1), abs=TOL)


@pytest.mark.parametrize(
    ("method", "order"),
    [("euler_explicito", 1), ("euler_implicito", 1), ("heun", 2), ("rk4", 4)],
)
def test_convergence_order(method, order):
    steps = np.array([160, 320, 640])
    error = []
    for n in steps:
        result = integrate(linear_step(method, -10.0), 1.0, 2.0, int(n))
        error.append(np.max(np.abs(result.y - np.exp(-10.0 * result.t))))
    assert observed_order(2.0 / steps, error)[-1] == pytest.approx(order, abs=0.1)


@pytest.mark.parametrize(("factory", "order"), [(explicit_euler, 1), (heun, 2), (rk4, 4)])
def test_order_on_a_nonautonomous_nonlinear_problem(factory, order):
    """y' = -2 t y², y(0) = 1 → y = 1/(1+t²): detecta errores en los t intermedios,
    que la ecuación de prueba (autónoma y lineal) no puede ver."""
    steps = np.array([40, 80, 160])
    error = [
        abs(integrate(factory(lambda t, y: -2.0 * t * y**2), 1.0, 1.5, int(n)).final
            - 1.0 / (1.0 + 1.5**2))
        for n in steps
    ]
    assert observed_order(1.5 / steps, error)[-1] == pytest.approx(order, abs=0.2)


def test_stability_of_the_activity_cases():
    """λ = -10: con Δt_nom = 0,05 todos decaen; con 0,30 solo Euler implícito."""
    for dt_nominal, stable in [(0.05, set(STABILITY_FUNCTIONS)), (0.30, {"euler_implicito"})]:
        n, _ = step_count(2.0, dt_nominal)
        decays = {
            m for m in STABILITY_FUNCTIONS
            if abs(integrate(linear_step(m, -10.0), 1.0, 2.0, n).final) < 1.0
        }
        assert decays == stable


def test_implicit_euler_system_matches_dense_solve_and_scalar_version():
    rng = np.random.default_rng(7)
    A = rng.normal(size=(6, 6)) - 5.0 * np.eye(6)
    u0 = rng.normal(size=6)
    step = ImplicitEulerSystem(A)
    result = integrate(step, u0, 0.3, 5)
    expected = u0
    for _ in range(5):
        expected = np.linalg.solve(np.eye(6) - result.dt * A, expected)
    assert result.final == pytest.approx(expected, abs=TOL)
    assert np.max(step.relative_residuals(result.y)) < TOL

    diagonal = integrate(ImplicitEulerSystem(np.diag([-10.0, -1.0])), np.ones(2), 1.0, 9).y
    for column, lam in enumerate((-10.0, -1.0)):
        scalar = integrate(implicit_euler_scalar(lam), 1.0, 1.0, 9).y
        assert diagonal[:, column] == pytest.approx(scalar, abs=TOL)


def test_implicit_euler_system_refactorizes_when_dt_changes():
    step = ImplicitEulerSystem(np.diag([-1.0, -2.0]))
    step(0.0, np.ones(2), 0.1)
    assert step(0.0, np.ones(2), 0.5) == pytest.approx([1 / 1.5, 1 / 2.0], abs=TOL)
