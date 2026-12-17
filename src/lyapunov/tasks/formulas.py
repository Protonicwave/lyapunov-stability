"""Tier 1: closed-form answers a physics undergraduate should know or can derive."""

import math
import random
from dataclasses import dataclass

from lyapunov.tasks.base import FormulaTask

LENGTH, TIME, DIMENSIONLESS = (1, 0), (0, 1), (0, 0)  # angles are dimensionless
SPEED, ACCELERATION, RATE = (1, -1), (1, -2), (0, -1)
GRAVITATIONAL_PARAMETER = (3, -2)  # mu = G M


@dataclass(frozen=True)
class PendulumPeriod(FormulaTask):
    tier = 1
    function = "period"
    signature = "period(length, g)"
    statement = (
        "returns the period in seconds of a simple pendulum of the given length in metres, in "
        "the small-angle limit, where g is the gravitational acceleration in m/s^2."
    )
    arguments = (LENGTH, ACCELERATION)
    result = TIME

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        return (rng.uniform(0.1, 10.0), rng.uniform(1.0, 25.0))

    def reference(self, *arguments: float) -> float:
        length, g = arguments
        return 2 * math.pi * math.sqrt(length / g)


@dataclass(frozen=True)
class DampedOscillator(FormulaTask):
    tier = 1
    function = "damped_position"
    signature = "damped_position(x0, omega0, gamma, t)"
    statement = (
        "returns x(t) for the underdamped oscillator x'' + 2*gamma*x' + omega0**2 * x = 0, "
        "released from rest at x(0) = x0, where 0 < gamma < omega0."
    )
    arguments = (LENGTH, RATE, RATE, TIME)
    result = LENGTH

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        omega0 = rng.uniform(0.5, 5.0)
        return (rng.uniform(-2.0, 2.0), omega0, rng.uniform(0.05, 0.9) * omega0, rng.uniform(0, 10))

    def reference(self, *arguments: float) -> float:
        x0, omega0, gamma, t = arguments
        omega = math.sqrt(omega0**2 - gamma**2)
        return (
            x0 * math.exp(-gamma * t) * (math.cos(omega * t) + gamma / omega * math.sin(omega * t))
        )


@dataclass(frozen=True)
class ProjectileRange(FormulaTask):
    tier = 1
    function = "landing_distance"
    signature = "landing_distance(v, theta, h, g)"
    statement = (
        "returns the horizontal distance travelled by a projectile launched at speed v and "
        "angle theta (radians above the horizontal) from height h above flat ground, when it "
        "hits the ground, with no air resistance and gravitational acceleration g."
    )
    arguments = (SPEED, DIMENSIONLESS, LENGTH, ACCELERATION)
    result = LENGTH

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        return (
            rng.uniform(1.0, 40.0),
            rng.uniform(0.1, 1.4),
            rng.uniform(0.0, 20.0),
            rng.uniform(1.0, 25.0),
        )

    def reference(self, *arguments: float) -> float:
        v, theta, h, g = arguments
        vx, vy = v * math.cos(theta), v * math.sin(theta)
        return vx * (vy + math.sqrt(vy**2 + 2 * g * h)) / g


@dataclass(frozen=True)
class OrbitalPeriod(FormulaTask):
    tier = 1
    function = "orbital_period"
    signature = "orbital_period(r, v, mu)"
    statement = (
        "returns the period of the bound orbit of a body at distance r from a central mass, "
        "moving at speed v in any direction, where mu = G*M is the gravitational parameter."
    )
    arguments = (LENGTH, SPEED, GRAVITATIONAL_PARAMETER)
    result = TIME

    def sample(self, rng: random.Random) -> tuple[float, ...]:
        mu, r = rng.uniform(1.0, 10.0), rng.uniform(0.5, 5.0)
        # Bound needs v < sqrt(2 mu / r), the escape speed; 1.3 keeps clear of it.
        return (r, math.sqrt(mu / r) * rng.uniform(0.5, 1.3), mu)

    def reference(self, *arguments: float) -> float:
        r, v, mu = arguments
        semi_major_axis = 1 / (2 / r - v**2 / mu)  # from the vis-viva equation
        return 2 * math.pi * math.sqrt(semi_major_axis**3 / mu)
