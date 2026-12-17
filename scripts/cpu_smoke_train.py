"""Run one GRPO step on the CPU with a small model, to show the environment fits TRL.

This is M0's check that the environment format will carry into stage 3 unchanged. It proves the
plumbing (tool calls reach the sandbox, rewards reach the trainer), not that anything is learnt.

    uv sync --extra train --extra cpu
    uv run python scripts/cpu_smoke_train.py
"""

import argparse
import tempfile
from pathlib import Path

from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

from lyapunov.environment import Environment, dataset_rows
from lyapunov.schema import append_traces


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--traces", type=Path, default=Path("runs/cpu_smoke.jsonl"))
    args = parser.parse_args()

    environments: list[Environment] = []

    def make_environment() -> Environment:
        environment = Environment()
        environments.append(environment)
        return environment

    with tempfile.TemporaryDirectory() as output_dir:
        config = GRPOConfig(
            output_dir=output_dir,
            max_steps=1,
            per_device_train_batch_size=2,
            num_generations=2,
            max_completion_length=512,
            max_tool_calling_iterations=4,
            use_cpu=True,
            bf16=False,
            logging_steps=1,
            report_to="none",
            save_strategy="no",
        )
        trainer = GRPOTrainer(
            model=args.model,
            args=config,
            train_dataset=Dataset.from_list(dataset_rows("pendulum_period", range(4))),
            environment_factory=make_environment,
        )
        trainer.train()

    traces = [environment.trace for environment in environments if environment.trace is not None]
    args.traces.parent.mkdir(parents=True, exist_ok=True)
    append_traces(args.traces, traces)
    for trace in traces:
        calls = ", ".join(step.call.name for step in trace.steps) or "no tool calls"
        print(f"seed {trace.seed}: {calls}; reward {trace.reward}")
    print(trainer.state.log_history[-1])


if __name__ == "__main__":
    main()
