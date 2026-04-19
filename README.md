# Intelligent Traffic Signal Control with Deep Reinforcement Learning

This project demonstrates an end-to-end reinforcement learning workflow for adaptive
traffic signal control. A custom Gymnasium environment simulates a four-way intersection,
then value-based RL agents learn signal phase policies that can be compared against a
fixed-timer traffic light baseline.

The goal is to make the project useful as a resume-ready AI/ML artifact: it includes a
clear MDP formulation, a runnable simulator, DQN infrastructure, baseline benchmarking,
tests, configuration, and a roadmap toward richer evaluation, PPO, SUMO, and dashboard
extensions.

## Current Status

Implemented:

- Python package scaffold with `uv`-friendly dependency management.
- Gymnasium-compatible custom traffic environment.
- Configurable reward functions: waiting-time penalty, queue delta, throughput-delay,
  and pressure-based rewards.
- PyTorch Q-network, replay buffer, DQN agent, and Double DQN target logic flag.
- Fixed-timer baseline controller.
- Metrics collector for per-step and per-episode summaries.
- Minimal training CLI for DQN/DDQN.
- Pytest and Ruff verification.

Verified locally:

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
uv pip check --python .\.venv\Scripts\python.exe
```

## Why This Project Matters

Traditional traffic lights usually follow fixed cycles, even when one road is empty and
another is congested. This project frames the intersection as a Markov Decision Process:

- State: normalized vehicle counts, queue lengths, waiting times, and current phase.
- Action: choose one of four signal phases.
- Reward: reduce delay while maintaining throughput.
- Policy: learned by DQN or Double DQN from simulated experience.

That combination showcases practical AI/ML skills: environment design, reward shaping,
deep learning with PyTorch, off-policy RL, baseline comparison, reproducibility, testing,
and experiment planning.

## Project Structure

```text
RL/
|-- configs/
|   `-- default.yaml
|-- src/
|   `-- traffic_rl/
|       |-- agents/
|       |   |-- dqn_agent.py
|       |   |-- networks.py
|       |   `-- replay_buffer.py
|       |-- baselines/
|       |   `-- fixed_timer.py
|       |-- envs/
|       |   |-- rewards.py
|       |   `-- traffic_env.py
|       |-- evaluation/
|       |   `-- metrics.py
|       `-- training/
|           `-- train.py
|-- tests/
|-- IMPLEMENTATION_PLAN.md
|-- PROJECT_DESCRIPTION.md
|-- CURRENT_PROGRESS.md
|-- pyproject.toml
|-- requirements.txt
`-- uv.toml
```

## Setup

Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project with development dependencies:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e '.[dev]'
```

The repository includes `uv.toml`, which keeps the uv cache local to the project because
the default cache path on this machine errors during initialization.

## Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
```

## Train a DQN Agent

```powershell
.\.venv\Scripts\python.exe -m traffic_rl.training.train --agent dqn --config configs/default.yaml
```

Train Double DQN with the same training loop:

```powershell
.\.venv\Scripts\python.exe -m traffic_rl.training.train --agent ddqn --config configs/default.yaml
```

Training summaries are written to `results/`, and checkpoints are written to
`checkpoints/`. Both directories are ignored by git because they are generated artifacts.

## Environment Design

The custom environment tracks eight aggregate lanes:

- North/south/east/west through lanes.
- North/south/east/west left-turn lanes.

Each action chooses one signal phase:

| Action | Phase |
| --- | --- |
| 0 | North-south through green |
| 1 | East-west through green |
| 2 | North-south left green |
| 3 | East-west left green |

Traffic arrivals are sampled from per-lane Poisson processes. Green lanes discharge at a
configurable saturation rate, red lanes accumulate queues, and phase changes enforce
yellow clearance plus minimum green constraints.

The observation vector is:

```text
[vehicle_count_per_lane, queue_length_per_lane, wait_time_per_lane, current_phase_one_hot]
```

All observation features are clipped and normalized to `[0, 1]`.

## Next Milestones

1. Run longer DQN and Double DQN experiments with multiple random seeds.
2. Add an evaluation CLI that compares trained agents against the fixed-timer baseline.
3. Generate plots for reward convergence, average wait time, throughput, and phase usage.
4. Add PPO as the policy-gradient comparison.
5. Build a Streamlit dashboard for live inference demos.
6. Add SUMO integration as the high-fidelity extension.

## References

- Mnih et al., "Human-level control through deep reinforcement learning", Nature, 2015.
- Van Hasselt, Guez, and Silver, "Deep Reinforcement Learning with Double Q-learning",
  AAAI, 2016.
- Schulman et al., "Proximal Policy Optimization Algorithms", arXiv, 2017.
- Wei et al., "IntelliLight: A Reinforcement Learning Approach for Intelligent Traffic
  Light Control", KDD, 2018.
- Lopez et al., "Microscopic Traffic Simulation using SUMO", IEEE ITSC, 2018.

