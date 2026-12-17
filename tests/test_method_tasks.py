"""Tier 3: each check separates the asked-for method from its usual near misses."""

import math

import pytest

from lyapunov.sandbox import DockerSandbox
from lyapunov.tasks import TASKS
from lyapunov.tasks.methods import CrankNicolsonHeat, VerletOscillator, observed_order

VERLET = """
def verlet_step(x, v, dt, omega):
    a = -omega**2 * x
    x_new = x + v * dt + 0.5 * a * dt**2
    return x_new, v + 0.5 * (a - omega**2 * x_new) * dt
"""
EULER = "def verlet_step(x, v, dt, omega):\n    return x + v * dt, v - omega**2 * x * dt\n"
MIDPOINT = """
def verlet_step(x, v, dt, omega):
    xm, vm = x + 0.5 * dt * v, v - 0.5 * dt * omega**2 * x
    return x + dt * vm, v - dt * omega**2 * xm
"""
RK4 = """
def verlet_step(x, v, dt, omega):
    f = lambda x, v: (v, -omega**2 * x)
    k1 = f(x, v)
    k2 = f(x + dt / 2 * k1[0], v + dt / 2 * k1[1])
    k3 = f(x + dt / 2 * k2[0], v + dt / 2 * k2[1])
    k4 = f(x + dt * k3[0], v + dt * k3[1])
    return (x + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))
"""
STANDING_STILL = "def verlet_step(x, v, dt, omega):\n    return x, v\n"

TRIDIAGONAL = """
import numpy as np
from scipy.linalg import solve_banded
def _solve(u, r, implicit, explicit):
    n = len(u) - 2
    rhs = u[1:-1] * (1 - 2 * r * explicit)
    rhs[1:] += r * explicit * u[1:-2]
    rhs[:-1] += r * explicit * u[2:-1]
    bands = np.zeros((3, n))
    bands[0, 1:] = bands[2, :-1] = -r * implicit
    bands[1] = 1 + 2 * r * implicit
    out = np.zeros_like(u)
    out[1:-1] = solve_banded((1, 1), bands, rhs)
    return out
"""
CRANK_NICOLSON = TRIDIAGONAL + "def cn_step(u, r):\n    return _solve(u, r, 0.5, 0.5)\n"
BACKWARD_EULER = TRIDIAGONAL + "def cn_step(u, r):\n    return _solve(u, r, 1.0, 0.0)\n"
FTCS = TRIDIAGONAL + "def cn_step(u, r):\n    return _solve(u, r, 0.0, 1.0)\n"
ADDS_A_POINT = (
    TRIDIAGONAL + "def cn_step(u, r):\n    return np.append(_solve(u, r, 0.5, 0.5), 0.0)\n"
)


@pytest.mark.parametrize(
    ("submission", "detail"),
    [
        (VERLET, "accuracy 3/3; second-order convergence 3/3; energy drift 3/3"),
        (MIDPOINT, "accuracy 3/3; second-order convergence 3/3; energy drift 0/3"),
        (RK4, "accuracy 3/3; second-order convergence 0/3; energy drift 0/3"),
        (EULER, "accuracy 0/3; second-order convergence 0/3; energy drift 0/3"),
        (STANDING_STILL, "accuracy 0/3; second-order convergence 0/3; energy drift 0/3"),
    ],
)
@pytest.mark.parametrize("seed", [0, 1])
def test_verlet_checks_tell_the_methods_apart(
    sandbox: DockerSandbox, submission: str, detail: str, seed: int
) -> None:
    assert VerletOscillator(seed).check(submission, sandbox).detail == detail


def test_scores_are_the_fraction_of_checks_passed(sandbox: DockerSandbox) -> None:
    assert VerletOscillator(0).check(VERLET, sandbox).score == 1.0
    assert VerletOscillator(0).check(MIDPOINT, sandbox).score == pytest.approx(6 / 9)


@pytest.mark.parametrize(
    ("submission", "detail"),
    [
        (CRANK_NICOLSON, "accuracy 2/2; second-order convergence 2/2; stability 2/2"),
        (BACKWARD_EULER, "accuracy 2/2; second-order convergence 0/2; stability 2/2"),
        (FTCS, "accuracy 2/2; second-order convergence 0/2; stability 0/2"),
        (ADDS_A_POINT, "accuracy 0/2; second-order convergence 0/2; stability 0/2"),
    ],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_crank_nicolson_checks_tell_the_methods_apart(
    sandbox: DockerSandbox, submission: str, detail: str, seed: int
) -> None:
    assert CrankNicolsonHeat(seed).check(submission, sandbox).detail == detail


@pytest.mark.parametrize("task_id", ["verlet_oscillator", "crank_nicolson_heat"])
def test_a_broken_submission_scores_zero_and_says_why(sandbox: DockerSandbox, task_id: str) -> None:
    result = TASKS[task_id](0).check("def unrelated():\n    pass\n", sandbox)
    assert result.score == 0.0
    assert "NameError" in result.detail


def test_prompts_name_the_function_and_what_is_checked() -> None:
    assert "`verlet_step(x, v, dt, omega)`" in VerletOscillator(0).prompt()
    assert "stability at r = 10" in CrankNicolsonHeat(0).prompt()


def test_observed_order_is_infinite_when_the_finer_error_is_zero() -> None:
    assert observed_order(1e-3, 2.5e-4) == pytest.approx(2.0)
    assert observed_order(1e-3, 0.0) == math.inf


def test_tiers_split_four_four_two() -> None:
    tiers = [TASKS[task_id](0).tier for task_id in TASKS]
    assert (len(TASKS), tiers.count(1), tiers.count(2), tiers.count(3)) == (10, 4, 4, 2)
