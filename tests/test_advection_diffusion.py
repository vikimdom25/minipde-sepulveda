"""Actividad 2, pasos 3 y 4: advección-difusión periódica, von Neumann y convergencia."""

import numpy as np
import pytest

from minipde.models.advection_diffusion import (
    amplification_explicit_euler,
    assemble_advection_diffusion,
    eigenvalues,
    exact_solution,
    is_explicit_euler_stable,
    mesh_parameters,
    periodic_first_derivative,
    periodic_grid,
    periodic_second_derivative,
    semidiscrete_solution,
)
from minipde.time_integration import (
    ImplicitEulerSystem,
    explicit_euler,
    integrate,
    stability_explicit_euler,
    step_count,
)
from minipde.verification import observed_order

TOL = 1e-12
A_ADV, NU, T = 1.0, 0.05, 0.2


# --- Operadores espaciales ---------------------------------------------------


def test_periodic_grid_excludes_right_endpoint():
    x = periodic_grid(40)
    assert x.size == 40 and x[0] == 0.0
    assert x[-1] == pytest.approx(1.0 - 1.0 / 40, abs=TOL)
    with pytest.raises(ValueError):
        periodic_grid(2)
    with pytest.raises(TypeError):
        periodic_grid(10.0)


def test_periodic_indices_in_first_and_last_rows():
    """La fila 0 usa el nodo M-1 y la fila M-1 usa el nodo 0."""
    M, h = 5, 0.2
    D1 = periodic_first_derivative(M).toarray() * 2 * h
    D2 = periodic_second_derivative(M).toarray() * h**2
    assert D1[0] == pytest.approx([0, 1, 0, 0, -1], abs=TOL)
    assert D1[-1] == pytest.approx([1, 0, 0, -1, 0], abs=TOL)
    assert D2[0] == pytest.approx([-2, 1, 0, 0, 1], abs=TOL)
    assert D2[-1] == pytest.approx([1, 0, 0, 1, -2], abs=TOL)


@pytest.mark.parametrize("M", [3, 8, 41])
def test_operators_match_definition_with_np_roll(M):
    U = np.random.default_rng(M).normal(size=M)
    h = 1.0 / M
    right, left = np.roll(U, -1), np.roll(U, 1)
    assert periodic_first_derivative(M) @ U == pytest.approx((right - left) / (2 * h), abs=1e-10)
    assert periodic_second_derivative(M) @ U == pytest.approx(
        (right - 2 * U + left) / h**2, abs=1e-10
    )


@pytest.mark.parametrize("M", [20, 40, 80])
def test_operators_annihilate_constants(M):
    ones = np.ones(M)
    assert np.max(np.abs(periodic_first_derivative(M) @ ones)) <= TOL
    assert np.max(np.abs(periodic_second_derivative(M) @ ones)) <= TOL


def test_operators_commute_with_translations():
    """Desplazar los datos un nodo desplaza el resultado un nodo, también en el borde."""
    M = 17
    U = np.random.default_rng(3).normal(size=M)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    assert A @ np.roll(U, 1) == pytest.approx(np.roll(A @ U, 1), abs=1e-10)


# --- Euler explícito e implícito sobre el sistema ----------------------------


def test_explicit_euler_step_equals_matrix_form():
    M, dt = 40, 0.005
    A = assemble_advection_diffusion(M, A_ADV, NU)
    U = np.random.default_rng(0).normal(size=M)
    step = explicit_euler(lambda t, u: A @ u)
    expected = (np.eye(M) + dt * A.toarray()) @ U
    assert step(0.0, U, dt) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("method", ["explicit", "implicit"])
def test_total_mass_is_conserved(method):
    """Con contorno periódico, Σ U_j se conserva: las columnas de A suman cero."""
    M = 40
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = 1.0 + np.sin(2 * np.pi * periodic_grid(M))
    step = explicit_euler(lambda t, u: A @ u) if method == "explicit" else ImplicitEulerSystem(A)
    result = integrate(step, u0, T, 40)
    assert result.y.sum(axis=1) == pytest.approx(np.full(41, u0.sum()), abs=1e-10)


# --- Von Neumann y espectro --------------------------------------------------


@pytest.mark.parametrize("M", [20, 41])
def test_eigenvalues_match_fourier_modes(M):
    """A v_k = λ_k v_k para cada modo de Fourier (sin depender de un orden de eigvals)."""
    A = assemble_advection_diffusion(M, A_ADV, NU)
    j = np.arange(M)
    V = np.exp(2j * np.pi * np.outer(j, j) / M)  # columna k: modo k
    assert np.max(np.abs(A @ V - V * eigenvalues(M, A_ADV, NU))) < 1e-9


def test_amplification_factor_is_r_of_dt_lambda():
    M, dt = 40, 0.005
    r, C = mesh_parameters(M, dt, A_ADV, NU)
    assert (r, C) == pytest.approx((0.4, 0.2), abs=TOL)
    theta = 2 * np.pi * np.arange(M) / M
    G = amplification_explicit_euler(theta, r, C)
    assert G == pytest.approx(
        stability_explicit_euler(dt * eigenvalues(M, A_ADV, NU)), abs=TOL
    )


def test_numerical_mode_grows_as_predicted_by_von_neumann():
    """Amplitud del modo k = 15 tras N pasos: 0,1·|G(θ)|^N, también si es inestable."""
    M, k = 40, 15
    n, dt = step_count(T, 0.6 / M**2 / NU)
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = 0.1 * np.sin(2 * np.pi * k * periodic_grid(M))
    final = integrate(explicit_euler(lambda t, u: A @ u), u0, T, n).final
    amplitude = 2.0 * abs(np.fft.rfft(final)[k]) / M
    G = amplification_explicit_euler(2 * np.pi * k / M, *mesh_parameters(M, dt, A_ADV, NU))
    assert abs(G) > 1.0
    assert amplitude == pytest.approx(0.1 * abs(G) ** n, rel=1e-10)


def test_stability_conditions_are_necessary_and_sufficient():
    """Las dos condiciones equivalen a max|G| <= 1 en un barrido de (r, C)."""
    theta = np.concatenate([np.linspace(0, np.pi, 2001), np.logspace(-4, -1, 200)])
    for r in np.linspace(0.0, 0.7, 29):
        for C in np.linspace(0.0, 1.3, 27):
            margin = min(0.5 - r, 2 * r - C**2)
            if abs(margin) < 1e-3:  # en la propia frontera decide el redondeo
                continue
            stable = np.max(np.abs(amplification_explicit_euler(theta, r, C))) <= 1 + TOL
            assert is_explicit_euler_stable(r, C) == stable, (r, C)


def test_stability_of_the_activity_cases():
    for r_nominal, n_expected, stable in [(0.4, 40, True), (0.6, 27, False)]:
        n, dt = step_count(T, r_nominal / 40**2 / NU)
        r, C = mesh_parameters(40, dt, A_ADV, NU)
        assert n == n_expected
        assert is_explicit_euler_stable(r, C) is stable
    assert r == pytest.approx(16 / 27, abs=TOL) and C == pytest.approx(8 / 27, abs=TOL)


def test_implicit_euler_is_unconditionally_stable_here():
    """Re λ_k <= 0 ⇒ |1/(1 - Δt λ_k)| <= 1: la norma no crece ni con Δt enorme."""
    M = 40
    step = ImplicitEulerSystem(assemble_advection_diffusion(M, A_ADV, NU))
    u0 = np.random.default_rng(1).normal(size=M)
    for dt in (1e-3, 1.0, 1e3):
        assert np.linalg.norm(step(0.0, u0, dt)) <= np.linalg.norm(u0) * (1 + TOL)


# --- Soluciones de referencia y convergencia ---------------------------------


def test_exact_solution_satisfies_the_pde():
    """u_t + a u_x - ν u_xx = 0, con derivadas centradas de 4.º orden."""
    x, t, d = np.linspace(0, 1, 50), 0.07, 1e-3
    modes = {1: 1.0, 2: 0.3}

    def u(dx=0.0, dt=0.0):
        return exact_solution(x + dx, t + dt, modes, A_ADV, NU)

    def first(g):
        return (8 * (g(d) - g(-d)) - (g(2 * d) - g(-2 * d))) / (12 * d)

    u_t = first(lambda s: u(dt=s))
    u_x = first(lambda s: u(dx=s))
    u_xx = (16 * (u(d) + u(-d)) - (u(2 * d) + u(-2 * d)) - 30 * u()) / (12 * d**2)
    assert np.max(np.abs(u_t + A_ADV * u_x - NU * u_xx)) < 1e-7
    assert exact_solution(x, 0.0, {1: 1.0, 15: 0.1}, A_ADV, NU) == pytest.approx(
        np.sin(2 * np.pi * x) + 0.1 * np.sin(30 * np.pi * x), abs=TOL
    )


def test_semidiscrete_solution_matches_fourier_diagonalization():
    """exp(TA)U0 con ``expm`` frente a la solución modal con FFT (independiente)."""
    M = 40
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = np.random.default_rng(5).normal(size=M)
    modal = np.fft.ifft(np.exp(T * eigenvalues(M, A_ADV, NU)) * np.fft.fft(u0)).real
    assert semidiscrete_solution(A, u0, T) == pytest.approx(modal, abs=TOL)


def test_spatial_order_is_two():
    Ms = np.array([20, 40, 80])
    error = []
    for M in Ms:
        x = periodic_grid(int(M))
        A = assemble_advection_diffusion(int(M), A_ADV, NU)
        U = semidiscrete_solution(A, np.sin(2 * np.pi * x), T)
        error.append(np.max(np.abs(U - exact_solution(x, T, {1: 1.0}, A_ADV, NU))))
    assert observed_order(1.0 / Ms, error) == pytest.approx([2.0, 2.0], abs=0.05)


def test_implicit_euler_temporal_order_is_one():
    M, steps = 80, np.array([100, 200, 400, 800])
    A = assemble_advection_diffusion(M, A_ADV, NU)
    u0 = np.sin(2 * np.pi * periodic_grid(M))
    reference = semidiscrete_solution(A, u0, T)
    error = [
        np.max(np.abs(integrate(ImplicitEulerSystem(A), u0, T, int(n)).final - reference))
        for n in steps
    ]
    assert observed_order(T / steps, error) == pytest.approx([1.0] * 3, abs=0.05)
