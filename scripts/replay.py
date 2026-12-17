"""Replay every trace in a JSON Lines file and report any that do not reproduce exactly.

    uv run python scripts/replay.py runs/cpu_smoke.jsonl

Exits with status 1 if any trace diverges.
"""

import argparse
import sys
from pathlib import Path

from lyapunov.environment import Environment
from lyapunov.replay import replay
from lyapunov.schema import read_traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("traces", type=Path)
    args = parser.parse_args()

    environment = Environment()
    diverged = 0
    for number, trace in enumerate(read_traces(args.traces), start=1):
        report = replay(trace, environment)
        label = f"trace {number} ({trace.task_id}, seed {trace.seed}, {len(trace.steps)} steps)"
        if report.identical:
            print(f"{label}: identical")
            continue
        diverged += 1
        print(f"{label}: diverged")
        for divergence in report.divergences:
            print(f"  step {divergence.step}: recorded {divergence.recorded!r}")
            print(f"  {' ' * len(str(divergence.step))}       replayed {divergence.replayed!r}")
        if not report.outcome_matches:
            print(f"  outcome: recorded {trace.reward}, replayed {report.replayed.reward}")
    sys.exit(1 if diverged else 0)


if __name__ == "__main__":
    main()
