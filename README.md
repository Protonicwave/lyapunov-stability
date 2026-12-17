# Lyapunov

Can a small model that writes physics code stay correct when its tools misbehave, and can
reinforcement learning make it do so? Lyapunov stability asks whether a system returns to
equilibrium after a disturbance. This project asks the same of tool-using models.

It has three stages, each releasable on its own:

1. A benchmark of physics simulation tasks, scored by automatic checks against hidden cases.
2. Record, replay and fault injection for the tools a model uses on those tasks.
3. Reinforcement learning (GRPO, through TRL) with faults injected during training.

Work is at M2: the ten stage 1 tasks, in three tiers, and replay of recorded traces.

## Setup

Runs on Linux or WSL2 with Docker Engine and [uv](https://docs.astral.sh/uv/).

```sh
docker build -t lyapunov-sandbox:0.1 sandbox/
uv sync
uv run pytest
```

To check the environment against TRL with one training step on the CPU:

```sh
uv sync --extra train --extra cpu
uv run python scripts/cpu_smoke_train.py
```

To check that recorded traces reproduce exactly:

```sh
uv run python scripts/replay.py runs/cpu_smoke.jsonl
```
