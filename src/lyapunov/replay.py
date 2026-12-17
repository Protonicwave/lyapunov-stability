"""Replay a recorded trace against a fresh environment and report where it differs.

The trace is the recording: `Environment` appends every tool call and its reply. Replaying runs
the same calls, in order, from the same task and seed. An identical replay shows the episode
was deterministic, so a fault injected into a later run is the only thing that changed it. A
divergence points at code whose output depends on time, randomness or the machine.
"""

from dataclasses import dataclass

from lyapunov.environment import TOOL_NAMES, Environment
from lyapunov.schema import Trace


@dataclass(frozen=True)
class Divergence:
    step: int
    recorded: str
    replayed: str


@dataclass(frozen=True)
class ReplayReport:
    replayed: Trace
    divergences: list[Divergence]
    outcome_matches: bool  # reward, check detail and diagnostics

    @property
    def identical(self) -> bool:
        return not self.divergences and self.outcome_matches


def replay(trace: Trace, environment: Environment) -> ReplayReport:
    unknown = {step.call.name for step in trace.steps} - set(TOOL_NAMES)
    if unknown:
        raise ValueError(f"trace calls tools the environment does not have: {sorted(unknown)}")
    environment.reset(task_id=trace.task_id, seed=trace.seed)
    divergences = []
    for index, step in enumerate(trace.steps):
        output = getattr(environment, step.call.name)(**step.call.arguments)
        if output != step.output:
            divergences.append(Divergence(index, step.output, output))
    replayed = environment.trace
    assert replayed is not None  # reset always sets it
    outcome = ("reward", "check_detail", "check_diagnostics")
    matches = all(getattr(trace, name) == getattr(replayed, name) for name in outcome)
    return ReplayReport(replayed, divergences, matches)
