import pytest

from lyapunov.environment import TOOL_NAMES, Environment
from lyapunov.replay import replay
from lyapunov.sandbox import DockerSandbox
from lyapunov.schema import Step, ToolCall, Trace

CORRECT = "import math\ndef period(length, g):\n    return 2 * math.pi * math.sqrt(length / g)\n"


@pytest.fixture
def environment(sandbox: DockerSandbox) -> Environment:
    return Environment(sandbox_factory=lambda: sandbox)


def record(environment: Environment, calls: list[tuple[str, str]]) -> Trace:
    environment.reset(task_id="pendulum_period", seed=4)
    for name, code in calls:
        getattr(environment, name)(code=code)
    assert environment.trace is not None
    return environment.trace


def test_tool_names_are_the_two_tools() -> None:
    # test_environment checks these are exactly the public methods TRL exposes.
    assert set(TOOL_NAMES) == {"run_python", "submit"}


def test_a_deterministic_episode_replays_identically(environment: Environment) -> None:
    # Files written in one step are read in a later one, so replay must keep step order and
    # start from a cleared sandbox.
    recorded = record(
        environment,
        [
            ("run_python", "open('/work/note', 'w').write('kept between steps')"),
            ("run_python", "print(open('/work/note').read())"),
            ("run_python", "raise ValueError('a failing step replays too')"),
            ("submit", CORRECT),
            ("submit", "def period(length, g):\n    return 0.0\n"),
        ],
    ).model_copy(deep=True)
    report = replay(recorded, environment)
    assert report.identical
    assert report.replayed == recorded


def test_code_that_depends_on_the_clock_diverges_at_that_step(environment: Environment) -> None:
    recorded = record(
        environment,
        [("run_python", "print(1)"), ("run_python", "import time; print(time.time_ns())")],
    ).model_copy(deep=True)
    report = replay(recorded, environment)
    assert not report.identical
    assert [divergence.step for divergence in report.divergences] == [1]
    assert report.divergences[0].recorded == recorded.steps[1].output
    assert report.outcome_matches


def test_a_different_outcome_is_reported_even_when_every_step_matches(
    environment: Environment,
) -> None:
    recorded = record(environment, [("submit", CORRECT)]).model_copy(deep=True)
    tampered = recorded.model_copy(update={"reward": 0.2})
    report = replay(tampered, environment)
    assert report.divergences == []
    assert not report.outcome_matches
    assert not report.identical


def test_a_trace_calling_an_unknown_tool_is_refused(environment: Environment) -> None:
    trace = Trace(
        task_id="pendulum_period",
        seed=0,
        prompt="p",
        steps=[Step(call=ToolCall(name="reset", arguments={}), output="")],
    )
    with pytest.raises(ValueError, match=r"\['reset'\]"):
        replay(trace, environment)
