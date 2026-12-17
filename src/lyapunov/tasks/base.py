"""What every task shares: the protocol, the sandbox harness and the formula-task template.

Submitted code runs in the sandbox, but expected values are computed and compared on the host,
so the model's code never sees them. The harness keeps its own references to `json.dumps` and
stdout before running the submission in a separate namespace, and tags its output line with a
random nonce, so code that prints or patches its way to a fake result line scores nothing. Code
that tampers with builtins or function objects could still fool it; the sandbox stops that code
from doing harm, not from cheating.
"""

import json
import math
import random
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from lyapunov.sandbox import DockerSandbox

# Exponents of (length, time) in a quantity's units: a speed is (1, -1), an angle (0, 0).
Dimension = tuple[int, int]
UNITS = ("length", "time")


@dataclass(frozen=True)
class CheckResult:
    score: float  # in [0, 1]
    detail: str  # what the score was made of
    diagnostics: str = ""  # findings that are reported but not scored


class Task(Protocol):
    @property
    def tier(self) -> int: ...

    def prompt(self) -> str: ...

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult: ...


def run_harness(sandbox: DockerSandbox, submission: str, function: str, body: str) -> Any:
    """Run `submission`, bind its `function`, then run `body`, which must set `_results`.

    Returns the JSON-decoded `_results`, or a string saying why there are none.
    """
    nonce = secrets.token_hex(8)
    script = (
        "import json as _json, sys as _sys\n"
        "_dumps, _write = _json.dumps, _sys.stdout.write\n"
        "_namespace = {'__name__': 'submission'}\n"
        f"exec(compile({submission!r}, '<submission>', 'exec'), _namespace)\n"
        f"{function} = eval({function!r}, _namespace)\n"
        f"{body}\n"
        f"_write({nonce!r} + _dumps(_results) + '\\n')\n"
    )
    result = sandbox.run_python(script)
    if result.timed_out:
        return "timed out"
    for line in reversed(result.stdout.splitlines()):
        if line.startswith(nonce):
            return json.loads(line.removeprefix(nonce))
    return f"no result (exit code {result.exit_code}): {result.stderr.strip()[-500:]}"


def footer(function: str) -> str:
    return (
        f" You can test code with `run_python`; numpy and scipy are installed. When you are "
        f"done, call `submit` once with the code defining `{function}`."
    )


@dataclass(frozen=True)
class FormulaTask(ABC):
    """A task whose answer is one number, computed from the arguments by a function.

    Scored on hidden cases against `reference`. Also reports, unscored, whether the answer
    rescales correctly when the length or time unit changes: a dimensional-consistency check
    that needs no knowledge of the right formula.
    """

    seed: int

    tier: ClassVar[int]
    function: ClassVar[str]
    signature: ClassVar[str]
    statement: ClassVar[str]
    arguments: ClassVar[tuple[Dimension, ...]]
    result: ClassVar[Dimension]
    tolerance: ClassVar[float] = 1e-6  # relative, with the same absolute floor
    cases: ClassVar[int] = 5
    unit_cases: ClassVar[int] = 2

    @abstractmethod
    def sample(self, rng: random.Random) -> tuple[float, ...]:
        """Draw one valid set of arguments."""

    @abstractmethod
    def reference(self, *arguments: float) -> float: ...

    def prompt(self) -> str:
        return (
            f"Write a Python function `{self.signature}` that {self.statement} It must be "
            f"accurate to within {self.tolerance:g}, relative, or absolute for values near zero."
            + footer(self.function)
        )

    def check(self, submission: str, sandbox: DockerSandbox) -> CheckResult:
        rng = random.Random(self.seed)
        cases = [self.sample(rng) for _ in range(self.cases)]
        rescaled: list[tuple[str, int, tuple[float, ...], float]] = []
        for axis, unit in enumerate(UNITS):
            factor = rng.uniform(2.0, 5.0)
            for index in range(self.unit_cases):
                arguments = tuple(
                    value * factor ** dimension[axis]
                    for value, dimension in zip(cases[index], self.arguments, strict=True)
                )
                rescaled.append((unit, index, arguments, factor ** self.result[axis]))

        inputs = cases + [arguments for _, _, arguments, _ in rescaled]
        body = f"_results = [float({self.function}(*_case)) for _case in {inputs!r}]"
        outputs = run_harness(sandbox, submission, self.function, body)
        if isinstance(outputs, str):
            return CheckResult(0.0, outputs)

        passed = sum(
            self.close(output, self.reference(*case))
            for output, case in zip(outputs, cases, strict=False)
        )
        consistent: dict[str, int] = {}
        for position, (unit, index, _, factor) in enumerate(rescaled, start=len(cases)):
            ok = self.close(outputs[position], outputs[index] * factor)
            consistent[unit] = consistent.get(unit, 0) + ok
        diagnostics = "; ".join(
            f"{unit} unit change {count}/{self.unit_cases}" for unit, count in consistent.items()
        )
        return CheckResult(
            passed / self.cases, f"{passed}/{self.cases} hidden cases passed", diagnostics
        )

    def close(self, actual: float, expected: float) -> bool:
        return math.isclose(actual, expected, rel_tol=self.tolerance, abs_tol=self.tolerance)
