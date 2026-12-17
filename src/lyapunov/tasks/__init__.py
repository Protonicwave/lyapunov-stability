"""The benchmark's tasks, by id. Tier 1 is closed-form, tier 2 numerical, tier 3 methods."""

from collections.abc import Callable

from lyapunov.tasks.base import CheckResult, Task
from lyapunov.tasks.formulas import DampedOscillator, OrbitalPeriod, PendulumPeriod, ProjectileRange
from lyapunov.tasks.methods import CrankNicolsonHeat, VerletOscillator
from lyapunov.tasks.numerical import (
    LargeAmplitudePendulum,
    QuadraticDragRange,
    RodTemperature,
    TrueAnomaly,
)

TASKS: dict[str, Callable[[int], Task]] = {
    "pendulum_period": PendulumPeriod,
    "damped_oscillator": DampedOscillator,
    "projectile_range": ProjectileRange,
    "orbital_period": OrbitalPeriod,
    "large_amplitude_pendulum": LargeAmplitudePendulum,
    "quadratic_drag_range": QuadraticDragRange,
    "true_anomaly": TrueAnomaly,
    "rod_temperature": RodTemperature,
    "verlet_oscillator": VerletOscillator,
    "crank_nicolson_heat": CrankNicolsonHeat,
}

__all__ = ["TASKS", "CheckResult", "PendulumPeriod", "Task"]
