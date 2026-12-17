from pathlib import Path

from lyapunov.schema import Step, ToolCall, Trace, append_traces, read_traces


def test_traces_round_trip_through_json_lines(tmp_path: Path) -> None:
    path = tmp_path / "traces.jsonl"
    first = Trace(
        task_id="pendulum_period",
        seed=1,
        prompt="p",
        steps=[Step(call=ToolCall(name="run_python", arguments={"code": "print(1)"}), output="1")],
        reward=0.4,
        check_detail="2/5 hidden cases passed",
    )
    second = Trace(task_id="pendulum_period", seed=2, prompt="p")
    append_traces(path, [first])
    append_traces(path, [second])
    assert read_traces(path) == [first, second]
