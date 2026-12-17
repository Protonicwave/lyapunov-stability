"""Tier 2: answers that need a special function, a root-finder, a series or an ODE solver."""

import math
import random
from dataclasses import dataclass
from typing import cast

from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import ellipk

from lyapunov.tasks.base import FormulaTask
from lyapunov.tasks.formulas import (
    ACCELERATION,
    DIMENSIONLESS,
    GRAVITATIONAL_PARAMETER,
    LENGTH,
    SPEED,
    TIME,
)

DIFFUSIVITY = (2, -1)
PER_LENGTH = (-1, 0)


@dataclass(frozen=True)
class LargeAmplitudePendulum(FormulaTask):
    tier = 2
    function = "exact_period"
    signature = "exact_period(length, g, theta0)"
    statement = (
        "returns the period of a simple pendulum of the given length released from rest at "
        "angle theta0 radians (0 < theta0 < pi), without the small-angle approximation, where "
        "g is the gravitational acceleration."
    )
    arguments = (LENGTH, ACCELERATION, DIMENSIONLESS)
    result = TIME

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        return (rng.uniform(0.1, 10.0), rng.uniform(1.0, 25.0), rng.uniform(0.1, 3.0))

    def reference(self, *arguments: float) -> float:
        length, g, theta0 = arguments
        # scipy's ellipk takes the parameter m = k**2, with modulus k = sin(theta0 / 2).
        return 4 * math.sqrt(length / g) * float(ellipk(math.sin(theta0 / 2) ** 2))


@dataclass(frozen=True)
class QuadraticDragRange(FormulaTask):
    tier = 2
    function = "drag_range"
    signature = "drag_range(v, theta, g, k)"
    statement = (
        "returns the horizontal distance travelled by a point mass launched from flat ground "
        "at speed v and angle theta (radians above the horizontal) when it lands, where its "
        "acceleration is -g in the vertical direction plus quadratic drag -k*|u|*u for "
        "velocity u, with k > 0 in units of 1/length."
    )
    arguments = (SPEED, DIMENSIONLESS, ACCELERATION, PER_LENGTH)
    result = LENGTH

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        return (
            rng.uniform(5.0, 50.0),
            rng.uniform(0.2, 1.3),
            rng.uniform(5.0, 15.0),
            rng.uniform(0.001, 0.05),
        )

    def reference(self, *arguments: float) -> float:
        v, theta, g, k = arguments

        def motion(_: float, state: list[float]) -> list[float]:
            _, _, ux, uy = state
            speed = math.hypot(ux, uy)
            return [ux, uy, -k * speed * ux, -g - k * speed * uy]

        def landed(_: float, state: list[float]) -> float:
            return state[1]

        landed.terminal = True  # type: ignore[attr-defined]
        landed.direction = -1  # type: ignore[attr-defined]
        start = [0.0, 0.0, v * math.cos(theta), v * math.sin(theta)]
        # The landing event ends the integration; the upper time limit is never reached.
        flight = solve_ivp(
            motion,
            (0.0, 1e4),
            start,
            method="DOP853",
            events=landed,
            rtol=1e-12,
            atol=1e-12,
        )
        return float(flight.y_events[0][0][0])


@dataclass(frozen=True)
class TrueAnomaly(FormulaTask):
    tier = 2
    function = "true_anomaly"
    signature = "true_anomaly(a, e, mu, t)"
    statement = (
        "returns the true anomaly, in radians in [0, 2*pi), of a body on an elliptical orbit "
        "with semi-major axis a and eccentricity e (0 <= e < 1) about a central mass with "
        "gravitational parameter mu = G*M, a time t after it passed periapsis, where t is less "
        "than one orbital period."
    )
    arguments = (LENGTH, DIMENSIONLESS, GRAVITATIONAL_PARAMETER, TIME)
    result = DIMENSIONLESS

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        a, mu = rng.uniform(0.5, 5.0), rng.uniform(1.0, 10.0)
        period = 2 * math.pi * math.sqrt(a**3 / mu)
        return (a, rng.uniform(0.0, 0.9), mu, rng.uniform(0.01, 0.99) * period)

    def reference(self, *arguments: float) -> float:
        a, e, mu, t = arguments
        mean_anomaly = t * math.sqrt(mu / a**3)
        # Kepler's equation M = E - e sin E has exactly one root, and it lies in [0, 2 pi].
        kepler = lambda big_e: big_e - e * math.sin(big_e) - mean_anomaly  # noqa: E731
        eccentric = cast(float, brentq(kepler, 0, 2 * math.pi))
        return (
            2
            * math.atan2(
                math.sqrt(1 + e) * math.sin(eccentric / 2),
                math.sqrt(1 - e) * math.cos(eccentric / 2),
            )
            % (2 * math.pi)
        )


@dataclass(frozen=True)
class RodTemperature(FormulaTask):
    tier = 2
    function = "rod_temperature"
    signature = "rod_temperature(x, t, length, alpha)"
    statement = (
        "returns u(x, t) for the heat equation u_t = alpha * u_xx on a rod 0 <= x <= length "
        "whose ends are held at u = 0, with the triangular initial profile u(x, 0) = "
        "2*x/length for x <= length/2 and 2*(length - x)/length otherwise, at a time t > 0."
    )
    arguments = (LENGTH, TIME, LENGTH, DIFFUSIVITY)
    result = DIMENSIONLESS  # u is in units of the peak initial temperature
    terms = 400  # odd Fourier modes summed; the slowest-decaying term left out is below 1e-30

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        length, alpha = rng.uniform(0.5, 3.0), rng.uniform(0.1, 2.0)
        diffusion_time = length**2 / alpha
        return (
            rng.uniform(0.05, 0.95) * length,
            rng.uniform(0.002, 0.2) * diffusion_time,
            length,
            alpha,
        )

    def reference(self, *arguments: float) -> float:
        x, t, length, alpha = arguments
        total = 0.0
        for index in range(self.terms):
            n = 2 * index + 1
            coefficient = 8 / (n * math.pi) ** 2 * (-1) ** index
            decay = math.exp(-alpha * (n * math.pi / length) ** 2 * t)
            total += coefficient * math.sin(n * math.pi * x / length) * decay
        return total
