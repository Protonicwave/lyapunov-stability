"""The format shared by every stage: what a model asked for, what came back, and the outcome."""

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    arguments: dict[str, Any]


class Step(BaseModel):
    """One tool call and the text the model received in reply."""

    model_config = ConfigDict(extra="forbid")

    call: ToolCall
    output: str


class Trace(BaseModel):
    """The full record of one attempt at one task."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    seed: int
    prompt: str
    steps: list[Step] = []
    reward: float | None = None
    check_detail: str | None = None
    check_diagnostics: str | None = None


def append_traces(path: Path, traces: list[Trace]) -> None:
    """Append traces to a JSON Lines file, one trace per line."""
    with path.open("a", encoding="utf-8") as file:
        for trace in traces:
            file.write(trace.model_dump_json() + "\n")


def read_traces(path: Path) -> list[Trace]:
    with path.open(encoding="utf-8") as file:
        return [Trace.model_validate_json(line) for line in file]
