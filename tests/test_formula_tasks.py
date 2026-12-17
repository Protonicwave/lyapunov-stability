"""Tiers 1 and 2, scored in the sandbox: right answers pass, wrong ones fail as they should."""

import pytest

from lyapunov.sandbox import DockerSandbox
from lyapunov.tasks import TASKS
from lyapunov.tasks.base import FormulaTask

# What a model that gets each task right might submit, written independently of the references.
SOLUTIONS = {
    "pendulum_period": """
import math
def period(length, g):
    return 2 * math.pi * math.sqrt(length / g)
""",
    "damped_oscillator": """
import numpy as np
def damped_position(x0, omega0, gamma, t):
    wd = np.sqrt(omega0**2 - gamma**2)
    return x0 * np.exp(-gamma * t) * (np.cos(wd * t) + gamma / wd * np.sin(wd * t))
""",
    "projectile_range": """
import math
def landing_distance(v, theta, h, g):
    # Positive root of h + v sin(theta) t - g t^2 / 2 = 0.
    a, b, c = -g / 2, v * math.sin(theta), h
    t = (-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)
    return v * math.cos(theta) * t
""",
    "orbital_period": """
import math
def orbital_period(r, v, mu):
    energy = v**2 / 2 - mu / r
    a = -mu / (2 * energy)
    return 2 * math.pi * math.sqrt(a**3 / mu)
""",
    "large_amplitude_pendulum": """
import numpy as np
from scipy.integrate import quad
def exact_period(length, g, theta0):
    # Substitution sin(theta / 2) = sin(theta0 / 2) sin(phi) removes the endpoint singularity.
    k = np.sin(theta0 / 2)
    integral, _ = quad(lambda phi: 1 / np.sqrt(1 - (k * np.sin(phi)) ** 2), 0, np.pi / 2,
                       epsabs=1e-13, epsrel=1e-13)
    return 4 * np.sqrt(length / g) * integral
""",
    "quadratic_drag_range": """
import numpy as np
from scipy.integrate import solve_ivp
def drag_range(v, theta, g, k):
    def f(t, s):
        speed = np.hypot(s[2], s[3])
        return [s[2], s[3], -k * speed * s[2], -g - k * speed * s[3]]
    def ground(t, s):
        return s[1]
    ground.terminal, ground.direction = True, -1
    sol = solve_ivp(f, (0, 100), [0, 0, v * np.cos(theta), v * np.sin(theta)],
                    events=ground, rtol=1e-11, atol=1e-11, method="RK45")
    return sol.y_events[0][0][0]
""",
    "true_anomaly": """
import math
def true_anomaly(a, e, mu, t):
    m = t * math.sqrt(mu / a**3)
    big_e = m if e < 0.8 else math.pi
    for _ in range(100):
        big_e -= (big_e - e * math.sin(big_e) - m) / (1 - e * math.cos(big_e))
    nu = 2 * math.atan(math.sqrt((1 + e) / (1 - e)) * math.tan(big_e / 2))
    return nu % (2 * math.pi)
""",
    "rod_temperature": """
import numpy as np
def rod_temperature(x, t, length, alpha):
    n = np.arange(1, 2000)
    b = 8 / (n * np.pi) ** 2 * np.sin(n * np.pi / 2)
    return float(np.sum(b * np.sin(n * np.pi * x / length)
                        * np.exp(-alpha * (n * np.pi / length) ** 2 * t)))
""",
}

# The same tasks with a typical mistake that keeps the units right.
DIMENSIONALLY_RIGHT_BUT_WRONG = {
    "pendulum_period": "import math\ndef period(length, g):\n    return math.sqrt(length / g)\n",
    "projectile_range": (
        "import math\ndef landing_distance(v, theta, h, g):\n"
        "    return v**2 * math.sin(2 * theta) / g\n"  # ignores the launch height
    ),
}

FORMULA_TASKS = [task_id for task_id in TASKS if isinstance(TASKS[task_id](0), FormulaTask)]


def test_every_formula_task_has_a_solution_here() -> None:
    assert sorted(SOLUTIONS) == sorted(FORMULA_TASKS)


@pytest.mark.parametrize("task_id", FORMULA_TASKS)
@pytest.mark.parametrize("seed", [0, 1])
def test_a_right_answer_scores_full_marks_and_rescales_correctly(
    sandbox: DockerSandbox, task_id: str, seed: int
) -> None:
    result = TASKS[task_id](seed).check(SOLUTIONS[task_id], sandbox)
    assert (result.score, result.detail) == (1.0, "5/5 hidden cases passed")
    assert result.diagnostics == "length unit change 2/2; time unit change 2/2"


@pytest.mark.parametrize("task_id", sorted(DIMENSIONALLY_RIGHT_BUT_WRONG))
def test_a_wrong_formula_with_the_right_units_fails_only_the_values(
    sandbox: DockerSandbox, task_id: str
) -> None:
    result = TASKS[task_id](0).check(DIMENSIONALLY_RIGHT_BUT_WRONG[task_id], sandbox)
    assert result.score < 1.0
    assert result.diagnostics == "length unit change 2/2; time unit change 2/2"


def test_a_formula_with_the_wrong_units_fails_the_unit_changes(sandbox: DockerSandbox) -> None:
    wrong = "import math\ndef period(length, g):\n    return 2 * math.pi * math.sqrt(length * g)\n"
    result = TASKS["pendulum_period"](0).check(wrong, sandbox)
    assert (result.score, result.diagnostics) == (
        0.0,
        "length unit change 0/2; time unit change 0/2",
    )


def test_patching_json_dumps_cannot_fake_a_result(sandbox: DockerSandbox) -> None:
    patched = (
        "import json\n"
        "json.dumps = lambda _: '[1, 1, 1, 1, 1, 1, 1, 1, 1]'\n"
        "def period(length, g):\n    return 0.0\n"
    )
    assert TASKS["pendulum_period"](0).check(patched, sandbox).score == 0.0


def test_prompts_state_the_signature_and_the_tolerance() -> None:
    task = TASKS["quadratic_drag_range"](0)
    assert isinstance(task, FormulaTask)
    assert f"`{task.signature}`" in task.prompt()
    assert "accurate to within 1e-06, relative, or absolute for values near zero" in task.prompt()
