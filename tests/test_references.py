"""The reference answers, checked on the host against independent calculations.

A wrong reference would make the benchmark wrong, so each one is compared with a different
method: direct numerical integration, a limiting case or a round trip.
"""

import math
import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.integrate import solve_ivp

from lyapunov.tasks import TASKS
from lyapunov.tasks.base import UNITS, FormulaTask
from lyapunov.tasks.formulas import DampedOscillator, OrbitalPeriod, ProjectileRange
from lyapunov.tasks.methods import CrankNicolsonHeat
from lyapunov.tasks.numerical import (
    LargeAmplitudePendulum,
    QuadraticDragRange,
    RodTemperature,
    TrueAnomaly,
)

TIGHT = {"rtol": 1e-12, "atol": 1e-12, "method": "DOP853"}
FORMULA_TASKS = [task for task in TASKS.values() if isinstance(task(0), FormulaTask)]


def samples(task: FormulaTask, count: int = 3) -> list[tuple[float, ...]]:
    rng = random.Random(task.seed)
    return [task.sample(rng) for _ in range(count)]


@pytest.mark.parametrize("make", FORMULA_TASKS)
@settings(deadline=None, max_examples=25)
@given(seed=st.integers(0, 10**6), factor=st.floats(0.1, 10.0))
def test_references_rescale_as_their_declared_units_say(make, seed: int, factor: float) -> None:
    task = make(seed)
    (case,) = samples(task, 1)
    for axis in range(len(UNITS)):
        scaled = [v * factor ** d[axis] for v, d in zip(case, task.arguments, strict=True)]
        expected = task.reference(*case) * factor ** task.result[axis]
        assert math.isclose(task.reference(*scaled), expected, rel_tol=1e-8, abs_tol=1e-10)


def test_damped_oscillator_matches_integration() -> None:
    task = DampedOscillator(seed=4)
    for x0, omega0, gamma, t in samples(task):
        ode = solve_ivp(
            lambda _, s, w, b: [s[1], -2 * b * s[1] - w**2 * s[0]],
            (0, t),
            [x0, 0],
            args=(omega0, gamma),
            **TIGHT,
        )
        assert math.isclose(task.reference(x0, omega0, gamma, t), ode.y[0, -1], abs_tol=1e-9)


def test_projectile_range_reduces_to_the_level_ground_formula() -> None:
    task = ProjectileRange(seed=0)
    v, theta, g = 12.0, 0.7, 9.81
    assert math.isclose(task.reference(v, theta, 0.0, g), v**2 * math.sin(2 * theta) / g)


def test_orbital_period_matches_an_integrated_orbit() -> None:
    task = OrbitalPeriod(seed=2)
    for r, v, mu in samples(task):
        period = task.reference(r, v, mu)
        # Launch at 60 degrees to the radius; after one period the body is back where it began.
        start = [r, 0.0, v * math.cos(1.0), v * math.sin(1.0)]

        def gravity(_: float, s: list[float], mu: float = mu) -> list[float]:
            d3 = math.hypot(s[0], s[1]) ** 3
            return [s[2], s[3], -mu * s[0] / d3, -mu * s[1] / d3]

        end = solve_ivp(gravity, (0, period), start, **TIGHT).y[:, -1]
        assert np.allclose(end, start, atol=1e-7)


def test_large_amplitude_period_matches_integration_and_the_small_angle_limit() -> None:
    task = LargeAmplitudePendulum(seed=0)
    length, g = 2.0, 9.81
    assert math.isclose(task.reference(length, g, 1e-4), 2 * math.pi * math.sqrt(length / g))
    for theta0 in (0.5, 2.0, 3.0):

        def swung_through_bottom(_: float, s: list[float]) -> float:
            return s[0]

        swung_through_bottom.terminal = True  # type: ignore[attr-defined]
        quarter = solve_ivp(
            lambda _, s: [s[1], -g / length * math.sin(s[0])],
            (0, 100),
            [theta0, 0.0],
            events=swung_through_bottom,
            **TIGHT,
        ).t_events[0][0]
        assert math.isclose(task.reference(length, g, theta0), 4 * quarter, rel_tol=1e-9)


def test_quadratic_drag_range_tends_to_the_vacuum_range() -> None:
    task = QuadraticDragRange(seed=0)
    v, theta, g = 20.0, 0.6, 9.81
    vacuum = v**2 * math.sin(2 * theta) / g
    assert math.isclose(task.reference(v, theta, g, 1e-9), vacuum, rel_tol=1e-6)
    assert task.reference(v, theta, g, 0.05) < task.reference(v, theta, g, 0.01) < vacuum


def test_true_anomaly_matches_an_integrated_orbit() -> None:
    task = TrueAnomaly(seed=5)
    for a, e, mu, t in samples(task):
        periapsis = a * (1 - e)
        speed = math.sqrt(mu * (1 + e) / periapsis)

        def gravity(_: float, s: list[float], mu: float = mu) -> list[float]:
            d3 = math.hypot(s[0], s[1]) ** 3
            return [s[2], s[3], -mu * s[0] / d3, -mu * s[1] / d3]

        x, y, _, _ = solve_ivp(gravity, (0, t), [periapsis, 0, 0, speed], **TIGHT).y[:, -1]
        angle = math.atan2(y, x) % (2 * math.pi)
        assert math.isclose(task.reference(a, e, mu, t), angle, abs_tol=1e-7)


def test_rod_temperature_matches_a_fine_grid_solution() -> None:
    task = RodTemperature(seed=0)
    length, alpha, points = 2.0, 0.5, 1000
    x = np.linspace(0, length, points + 1)
    start = np.minimum(2 * x / length, 2 * (length - x) / length)
    dx = length / points

    def heat(_: float, u: np.ndarray) -> np.ndarray:
        rate = np.zeros_like(u)
        rate[1:-1] = alpha * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        return rate

    for t in (0.01, 0.3, 2.0):
        u = solve_ivp(heat, (0, t), start, method="BDF", rtol=1e-10, atol=1e-12).y[:, -1]
        for j in (100, 333, 500, 928):
            assert math.isclose(task.reference(x[j], t, length, alpha), u[j], abs_tol=1e-5)


def test_discrete_heat_profile_is_exact_for_the_semi_discrete_equation() -> None:
    points, modes, t = 20, {1: 0.7, 2: -0.4, 19: 0.9}, 0.003
    start = np.array(CrankNicolsonHeat.profile(points, modes, 0.0))

    def semi_discrete(_: float, u: np.ndarray) -> np.ndarray:
        rate = np.zeros_like(u)
        rate[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) * points**2
        return rate

    numerical = solve_ivp(semi_discrete, (0, t), start, method="BDF", rtol=1e-11, atol=1e-13)
    assert np.allclose(CrankNicolsonHeat.profile(points, modes, t), numerical.y[:, -1], atol=1e-8)
