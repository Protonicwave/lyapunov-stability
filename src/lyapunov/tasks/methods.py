"""Tier 3: implement a numerical method, checked for the properties that define it.

The harness drives the submitted step function itself, so the method cannot hide behind an
adaptive library solver. Each hidden case scores three checks: accuracy against the exact
solution, the observed convergence order, and the method's defining long-run property. The last
two count only on cases that are accurate, because a step function that returns its input
unchanged conserves everything and is stable at every step size.
"""

import math
import random
from dataclasses import dataclass
from itertools import pairwise
from typing import ClassVar

import numpy as np

from lyapunov.sandbox import DockerSandbox
from lyapunov.tasks.base import CheckResult, footer, run_harness

ORDER_WINDOW = (1.8, 2.2)  # accepted observed order for a second-order method


def observed_order(coarse_error: float, fine_error: float) -> float:
    """Convergence order from errors at step sizes dt and dt / 2."""
    return math.log2(coarse_error / fine_error) if fine_error > 0 else math.inf


def second_order(errors: list[float]) -> bool:
    low, high = ORDER_WINDOW
    return all(low <= observed_order(*pair) <= high for pair in pairwise(errors))


def scored(passes: dict[str, int], cases: int) -> CheckResult:
    score = sum(passes.values()) / (len(passes) * cases)
    return CheckResult(
        score, "; ".join(f"{name} {count}/{cases}" for name, count in passes.items())
    )


@dataclass(frozen=True)
class VerletOscillator:
    seed: int

    tier = 3
    function: ClassVar[str] = "verlet_step"
    cases: ClassVar[int] = 3
    resolutions: ClassVar[tuple[int, ...]] = (100, 200, 400)
    long_run_steps: ClassVar[int] = 20000
    long_run_omega_dt: ClassVar[float] = 0.5
    accuracy: ClassVar[float] = 2e-3  # error at the finest resolution, relative to amplitude
    energy_drift: ClassVar[float] = 0.01  # change in mean energy, relative to the initial energy

    def prompt(self) -> str:
        return (
            "Write a Python function `verlet_step(x, v, dt, omega)` that advances the harmonic "
            "oscillator x'' = -omega**2 * x by one time step dt with the velocity Verlet method "
            "and returns the tuple `(x_new, v_new)`. It is checked for accuracy, for "
            "second-order convergence as dt is halved, and for energy that does not drift over "
            f"{self.long_run_steps} steps at omega*dt = {self.long_run_omega_dt}."
            + footer(self.function)
        )

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult:
        rng = random.Random(self.seed)
        cases = []
        for _ in range(self.cases):
            x0, v0, omega = rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0.5, 4.0)
            cases.append((x0, v0, omega, rng.uniform(2.0, 8.0) / omega))
        body = f"""
_results = []
for _x0, _v0, _omega, _duration in {cases!r}:
    _finals = []
    for _steps in {self.resolutions!r}:
        _x, _v = _x0, _v0
        for _ in range(_steps):
            _x, _v = verlet_step(_x, _v, _duration / _steps, _omega)
        _finals.append([float(_x), float(_v)])
    _x, _v, _energies = _x0, _v0, []
    for _ in range({self.long_run_steps}):
        _x, _v = verlet_step(_x, _v, {self.long_run_omega_dt} / _omega, _omega)
        _x, _v = float(_x), float(_v)
        # Products, not powers: a diverging method overflows to inf instead of raising.
        _energies.append(0.5 * _v * _v + 0.5 * _omega * _omega * _x * _x)
    _window = len(_energies) // 20
    _results.append(
        [_finals, sum(_energies[:_window]) / _window, sum(_energies[-_window:]) / _window]
    )
"""
        outputs = run_harness(sandbox, submission, self.function, body)
        if isinstance(outputs, str):
            return CheckResult(0.0, outputs)

        passes = {"accuracy": 0, "second-order convergence": 0, "energy drift": 0}
        for (x0, v0, omega, duration), (finals, first, last) in zip(cases, outputs, strict=True):
            amplitude = math.hypot(x0, v0 / omega)
            phase = omega * duration
            exact_x = x0 * math.cos(phase) + v0 / omega * math.sin(phase)
            exact_v = -x0 * omega * math.sin(phase) + v0 * math.cos(phase)
            errors = [math.hypot(x - exact_x, (v - exact_v) / omega) / amplitude for x, v in finals]
            if not errors[-1] < self.accuracy:  # also rejects NaN
                continue
            passes["accuracy"] += 1
            passes["second-order convergence"] += second_order(errors)
            energy = 0.5 * (v0**2 + omega**2 * x0**2)
            passes["energy drift"] += abs(last - first) / energy < self.energy_drift
        return scored(passes, self.cases)


@dataclass(frozen=True)
class CrankNicolsonHeat:
    seed: int

    tier = 3
    function: ClassVar[str] = "cn_step"
    cases: ClassVar[int] = 2
    accuracy_r: ClassVar[float] = 0.25
    accuracy_time: ClassVar[float] = 0.02
    accuracy: ClassVar[float] = 1e-2  # largest error, relative to the largest initial value
    order_time: ClassVar[float] = 0.05
    order_steps: ClassVar[tuple[int, ...]] = (10, 20, 40)
    stability_r: ClassVar[float] = 10.0
    stability_steps: ClassVar[int] = 100

    def prompt(self) -> str:
        return (
            "Write a Python function `cn_step(u, r)` for the heat equation u_t = alpha * u_xx "
            "on a rod whose ends are held at 0. `u` is a numpy array of the J + 1 grid values "
            "u[j] = u(j*dx) at one time, with u[0] = u[J] = 0, and r = alpha*dt/dx**2. Return "
            "the grid values one time step dt later, as an array of the same length, using the "
            "Crank-Nicolson method. It is checked for accuracy, for second-order convergence "
            f"in time as dt is halved, and for stability at r = {self.stability_r:g}."
            + footer(self.function)
        )

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult:
        rng = random.Random(self.seed)
        cases = []
        runs: list[tuple[list[float], float, int, bool]] = []
        for _ in range(self.cases):
            points = rng.randint(16, 40)
            # Two smooth modes and the roughest the grid holds, which is what breaks unstable
            # schemes. Sampled sine modes are exact eigenvectors of the discrete Laplacian.
            modes = {k: rng.choice((-1, 1)) * rng.uniform(0.5, 1.0) for k in (1, 2, points - 1)}
            smooth = {k: a for k, a in modes.items() if k < points - 1}
            accuracy_steps = round(self.accuracy_time * points**2 / self.accuracy_r)
            cases.append((points, modes, smooth, accuracy_steps))
            runs.append((self.profile(points, modes, 0.0), self.accuracy_r, accuracy_steps, False))
            for steps in self.order_steps:
                r = self.order_time * points**2 / steps
                runs.append((self.profile(points, smooth, 0.0), r, steps, False))
            runs.append(
                (self.profile(points, modes, 0.0), self.stability_r, self.stability_steps, True)
            )
        body = f"""
import numpy as _np
_results = []
for _u0, _r, _steps, _keep in {runs!r}:
    _u, _history = _np.array(_u0), []
    for _ in range(_steps):
        _u = _np.array([float(_value) for _value in cn_step(_u.copy(), _r)])
        if _keep:
            _history.append(_u.tolist())
    _results.append(_history if _keep else [_u.tolist()])
"""
        outputs = run_harness(sandbox, submission, self.function, body)
        if isinstance(outputs, str):
            return CheckResult(0.0, outputs)

        passes = {"accuracy": 0, "second-order convergence": 0, "stability": 0}
        runs_per_case = 2 + len(self.order_steps)
        for index, (points, modes, smooth, accuracy_steps) in enumerate(cases):
            first = index * runs_per_case
            accuracy_run, *order_runs, stability_run = outputs[first : first + runs_per_case]
            start = np.array(self.profile(points, modes, 0.0))
            elapsed = accuracy_steps * self.accuracy_r / points**2
            error = self.error(accuracy_run[-1], self.profile(points, modes, elapsed))
            if not error / np.abs(start).max() < self.accuracy:  # also rejects NaN
                continue
            passes["accuracy"] += 1
            exact = self.profile(points, smooth, self.order_time)
            passes["second-order convergence"] += second_order(
                [self.error(run[-1], exact) for run in order_runs]
            )
            limit = np.linalg.norm(start) * (1 + 1e-9)
            passes["stability"] += all(np.linalg.norm(u) <= limit for u in stability_run)
        return scored(passes, self.cases)

    @staticmethod
    def profile(points: int, modes: dict[int, float], time: float) -> list[float]:
        """Exact solution of the spatially discretised equation, with alpha = 1 and dx = 1/J."""
        x = np.arange(points + 1) / points
        u = np.zeros(points + 1)
        for k, amplitude in modes.items():
            decay_rate = 4 * np.sin(k * np.pi / (2 * points)) ** 2 * points**2
            u += amplitude * np.sin(k * np.pi * x) * np.exp(-decay_rate * time)
        return [float(value) for value in u]

    @staticmethod
    def error(actual: list[float], expected: list[float]) -> float:
        """Largest pointwise error; infinite if the grid size is wrong."""
        if len(actual) != len(expected):
            return math.inf
        return float(np.abs(np.array(actual) - np.array(expected)).max())
