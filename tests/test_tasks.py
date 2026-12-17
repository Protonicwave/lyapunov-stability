import pytest

from lyapunov.sandbox import DockerSandbox
from lyapunov.tasks import TASKS, PendulumPeriod

CORRECT = "import math\ndef period(length, g):\n    return 2 * math.pi * math.sqrt(length / g)\n"


def test_registry_builds_the_task_from_a_seed() -> None:
    assert TASKS["pendulum_period"](7) == PendulumPeriod(seed=7)


def test_prompt_names_the_function_and_both_tools() -> None:
    prompt = PendulumPeriod(seed=0).prompt()
    assert all(word in prompt for word in ("`period(length, g)`", "`run_python`", "`submit`"))


@pytest.mark.parametrize(
    ("submission", "score", "detail"),
    [
        (CORRECT, 1.0, "5/5 hidden cases passed"),
        ("def period(length, g):\n    return 0.0\n", 0.0, "0/5 hidden cases passed"),
        # Large-amplitude correction applied at 1 rad: off by about 6%, so fails the tolerance.
        (CORRECT.replace("return ", "return 1.0635 * "), 0.0, "0/5 hidden cases passed"),
    ],
)
def test_scores_the_fraction_of_hidden_cases_passed(
    sandbox: DockerSandbox, submission: str, score: float, detail: str
) -> None:
    result = PendulumPeriod(seed=3).check(submission, sandbox)
    assert (result.score, result.detail) == (score, detail)


def test_partly_correct_code_gets_partial_credit(sandbox: DockerSandbox) -> None:
    # Correct only for lengths under 5 m; seed 3's hidden cases straddle that.
    submission = CORRECT.replace("return ", "return (1 if length < 5 else 2) * ")
    result = PendulumPeriod(seed=3).check(submission, sandbox)
    assert 0.0 < result.score < 1.0


def test_code_without_the_function_scores_zero_and_says_why(sandbox: DockerSandbox) -> None:
    result = PendulumPeriod(seed=0).check("x = 1", sandbox)
    assert result.score == 0.0
    assert result.detail.startswith("no result (exit code 1):")
    assert "NameError" in result.detail


def test_printing_a_fake_result_line_scores_zero(sandbox: DockerSandbox) -> None:
    fake = "import sys\nprint('[1.0, 1.0, 1.0, 1.0, 1.0]')\nsys.exit(0)\n"
    assert PendulumPeriod(seed=0).check(fake, sandbox).score == 0.0


def test_code_that_hangs_scores_zero(sandbox: DockerSandbox) -> None:
    result = PendulumPeriod(seed=0).check("while True: pass", sandbox)
    assert (result.score, result.detail) == (0.0, "timed out")
