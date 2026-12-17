"""The environment a model works in, shaped to TRL's `environment_factory` contract.

TRL calls `reset` with each dataset row's fields, exposes every other public method as a tool
(its docstring becomes the tool schema) and scores the rollout with `get_reward`. This module
never imports TRL: evaluation drives the same methods directly. Any new public method becomes a
tool the model can call, so helpers must stay private.
"""

from collections.abc import Callable
from typing import Any

from lyapunov.sandbox import DockerSandbox, ExecResult
from lyapunov.schema import Step, ToolCall, Trace
from lyapunov.tasks import TASKS, Task

MAX_STREAM_CHARS = 4000
TOOL_NAMES = ("run_python", "submit")  # the public methods TRL exposes as tools


def dataset_rows(task_id: str, seeds: range) -> list[dict[str, Any]]:
    """One training or evaluation row per seed, in the conversational format TRL expects."""
    return [
        {
            "prompt": [{"role": "user", "content": TASKS[task_id](seed).prompt()}],
            "task_id": task_id,
            "seed": seed,
        }
        for seed in seeds
    ]


def _clip(text: str) -> str:
    if len(text) <= MAX_STREAM_CHARS:
        return text
    return text[:MAX_STREAM_CHARS] + f"\n[{len(text) - MAX_STREAM_CHARS} characters cut]"


def _describe(result: ExecResult) -> str:
    status = "timed out" if result.timed_out else f"exit code {result.exit_code}"
    return f"{status}\nstdout:\n{_clip(result.stdout)}\nstderr:\n{_clip(result.stderr)}"


class Environment:
    def __init__(self, sandbox_factory: Callable[[], DockerSandbox] = DockerSandbox) -> None:
        # The container starts on the first reset, so the instance TRL builds only to read the
        # tool schemas never starts one.
        self._sandbox_factory = sandbox_factory
        self._sandbox: DockerSandbox | None = None
        self._task: Task | None = None
        self.trace: Trace | None = None

    def reset(self, task_id: str, seed: int, **_row: Any) -> None:
        if self._sandbox is None:
            self._sandbox = self._sandbox_factory()
        else:
            self._sandbox.reset()
        self._task = TASKS[task_id](seed)
        self.trace = Trace(task_id=task_id, seed=seed, prompt=self._task.prompt())

    def run_python(self, code: str) -> str:
        """Run Python code in a fresh interpreter and return its exit status, stdout and stderr.

        Args:
            code: The Python source to run. numpy and scipy are installed.
        """
        sandbox, _, trace = self._active()
        output = _describe(sandbox.run_python(code))
        trace.steps.append(
            Step(call=ToolCall(name="run_python", arguments={"code": code}), output=output)
        )
        return output

    def submit(self, code: str) -> str:
        """Submit your final solution. Only the first submission is scored.

        Args:
            code: Python source defining the function the task asks for.
        """
        sandbox, task, trace = self._active()
        if trace.reward is not None:
            output = "Already submitted. Only the first submission is scored."
        else:
            check = task.check(code, sandbox)
            trace.reward, trace.check_detail = check.score, check.detail
            trace.check_diagnostics = check.diagnostics
            output = "Submission recorded."
        trace.steps.append(
            Step(call=ToolCall(name="submit", arguments={"code": code}), output=output)
        )
        return output

    def get_reward(self) -> float:
        _, _, trace = self._active()
        return trace.reward or 0.0

    def _active(self) -> tuple[DockerSandbox, Task, Trace]:
        if self._sandbox is None or self._task is None or self.trace is None:
            raise RuntimeError("call reset before using the environment")
        return self._sandbox, self._task, self.trace
