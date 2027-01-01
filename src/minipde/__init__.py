from minipde.linear_solvers import SolverResult, solve_linear_system, thomas
from minipde.mesh import uniform_grid
from minipde.nonlinear_solvers import (
    NonlinearResult,
    finite_difference_jacobian,
    newton_scalar,
    newton_system,
)
from minipde.operators import first_derivative, second_derivative
from minipde.poisson import assemble_poisson_1d, residual_norm, solve_poisson_1d
from minipde.time_integration import (
    ImplicitEulerSystem,
    explicit_euler,
    heun,
    implicit_euler_scalar,
    integrate,
    rk4,
    step_count,
)
from minipde.verification import l2_error, max_error, observed_order, relative_residual

__all__ = [
    "ImplicitEulerSystem",
    "NonlinearResult",
    "SolverResult",
    "assemble_poisson_1d",
    "explicit_euler",
    "finite_difference_jacobian",
    "first_derivative",
    "heun",
    "implicit_euler_scalar",
    "integrate",
    "l2_error",
    "max_error",
    "newton_scalar",
    "newton_system",
    "observed_order",
    "relative_residual",
    "residual_norm",
    "rk4",
    "second_derivative",
    "solve_linear_system",
    "solve_poisson_1d",
    "step_count",
    "thomas",
    "uniform_grid",
]
