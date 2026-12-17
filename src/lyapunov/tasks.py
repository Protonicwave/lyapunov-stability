"""Tasks: a prompt, and a check that scores submitted code against hidden cases.

Submitted code runs in the sandbox, but expected values are computed and compared on the host,
so the model's code never sees them. The harness tags its output line with a random nonce, so
code that prints a fake result line scores nothing.
"""

import json
import math
import random
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from lyapunov.sandbox import DockerSandbox


@dataclass(frozen=True)
class CheckResult:
    score: float  # in [0, 1]
    detail: str


class Task(Protocol):
    def prompt(self) -> str: ...

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult: ...


def call_in_sandbox(
    sandbox: DockerSandbox, submission: str, function: str, cases: list[list[float]]
) -> list[float] | str:
    """Call `function` from `submission` on each case; return the results, or why there are none."""
    nonce = secrets.token_hex(8)
    harness = (
        f"{submission}\n\n"
        "import json as _json\n"
        f"_results = [float({function}(*_case)) for _case in {cases!r}]\n"
        f"print({nonce!r} + _json.dumps(_results))\n"
    )
    result = sandbox.run_python(harness)
    if result.timed_out:
        return "timed out"
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(nonce):
            return json.loads(line.removeprefix(nonce))
    return f"no result (exit code {result.exit_code}): {result.stderr.strip()[-500:]}"


@dataclass(frozen=True)
class PendulumPeriod:
    """Toy task for M0: small-angle period of a simple pendulum, T = 2 pi sqrt(L / g)."""

    seed: int
    cases: int = 5
    relative_tolerance: float = 1e-6

    def prompt(self) -> str:
        return (
            "Write a Python function `period(length, g)` that returns the period in seconds of a "
            "simple pendulum of the given length in metres, in the small-angle limit, where g is "
            "the gravitational acceleration in m/s^2. You can test code with `run_python`. When "
            "you are done, call `submit` once with the code defining `period`."
        )

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult:
        rng = random.Random(self.seed)
        cases = [[rng.uniform(0.1, 10.0), rng.uniform(1.0, 25.0)] for _ in range(self.cases)]
        outputs = call_in_sandbox(sandbox, submission, "period", cases)
        if isinstance(outputs, str):
            return CheckResult(0.0, outputs)
        passed = sum(
            math.isclose(
                output, 2 * math.pi * math.sqrt(length / g), rel_tol=self.relative_tolerance
            )
            for output, (length, g) in zip(outputs, cases, strict=True)
        )
        return CheckResult(passed / self.cases, f"{passed}/{self.cases} hidden cases passed")


TASKS: dict[str, Callable[[int], Task]] = {"pendulum_period": PendulumPeriod}
