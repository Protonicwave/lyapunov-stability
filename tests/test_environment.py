import inspect

import pytest
from transformers.utils.chat_template_utils import get_json_schema

from lyapunov.environment import MAX_STREAM_CHARS, Environment, dataset_rows
from lyapunov.sandbox import DockerSandbox
from lyapunov.tasks import PendulumPeriod

CORRECT = "import math\ndef period(length, g):\n    return 2 * math.pi * math.sqrt(length / g)\n"


@pytest.fixture
def environment(sandbox: DockerSandbox) -> Environment:
    env = Environment(sandbox_factory=lambda: sandbox)
    env.reset(task_id="pendulum_period", seed=0, prompt=[{"role": "user", "content": "ignored"}])
    return env


def test_dataset_rows_carry_the_prompt_and_what_reset_needs() -> None:
    rows = dataset_rows("pendulum_period", range(2))
    assert [row["seed"] for row in rows] == [0, 1]
    assert rows[0]["task_id"] == "pendulum_period"
    assert rows[0]["prompt"] == [{"role": "user", "content": PendulumPeriod(seed=0).prompt()}]


def test_tools_are_exactly_the_public_methods_trl_will_expose() -> None:
    # Mirrors how TRL's GRPOTrainer discovers tools on an environment class.
    public = {
        name
        for name, _ in inspect.getmembers(Environment, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    assert public - {"reset", "get_reward"} == {"run_python", "submit"}


def test_tool_docstrings_produce_valid_schemas() -> None:
    for tool in (Environment.run_python, Environment.submit):
        schema = get_json_schema(tool)
        assert schema["function"]["parameters"]["required"] == ["code"]


def test_tools_refuse_to_run_before_reset() -> None:
    with pytest.raises(RuntimeError, match="call reset"):
        Environment().run_python("print(1)")


def test_first_reset_starts_a_sandbox_and_later_resets_clear_it(sandbox: DockerSandbox) -> None:
    started: list[DockerSandbox] = []

    def factory() -> DockerSandbox:
        started.append(sandbox)
        return sandbox

    env = Environment(sandbox_factory=factory)
    env.reset(task_id="pendulum_period", seed=0)
    env.run_python("open('/work/f', 'w').write('x')")
    env.reset(task_id="pendulum_period", seed=1)
    assert len(started) == 1
    assert "[]" in env.run_python("import os\nprint(os.listdir('/work'))")
    assert env.trace is not None
    assert env.trace.seed == 1


def test_run_python_returns_status_and_streams_and_records_a_step(environment: Environment) -> None:
    output = environment.run_python("print('hi')")
    assert output == "exit code 0\nstdout:\nhi\n\nstderr:\n"
    assert environment.trace is not None
    step = environment.trace.steps[0]
    assert (step.call.name, step.call.arguments, step.output) == (
        "run_python",
        {"code": "print('hi')"},
        output,
    )


def test_run_python_reports_a_timeout(environment: Environment) -> None:
    assert environment.run_python("while True: pass").startswith("timed out\n")


def test_run_python_cuts_long_output(environment: Environment) -> None:
    output = environment.run_python(f"print('x' * {MAX_STREAM_CHARS + 10})")
    assert "[11 characters cut]" in output  # the 10 extra plus the newline


def test_reward_is_zero_until_submitted(environment: Environment) -> None:
    assert environment.get_reward() == 0.0


def test_only_the_first_submission_is_scored(environment: Environment) -> None:
    assert environment.submit(CORRECT) == "Submission recorded."
    assert environment.submit("def period(length, g):\n    return 0.0\n").startswith("Already")
    assert environment.get_reward() == 1.0
    assert environment.trace is not None
    assert environment.trace.check_detail == "5/5 hidden cases passed"
    assert [step.call.name for step in environment.trace.steps] == ["submit", "submit"]


def test_submission_records_the_unscored_diagnostics(environment: Environment) -> None:
    environment.submit(CORRECT)
    assert environment.trace is not None
    assert environment.trace.check_diagnostics == "length unit change 2/2; time unit change 2/2"
