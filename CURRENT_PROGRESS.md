# Current Progress

Date: 2026-04-16

## Summary

The repository has moved from documentation-only to a runnable reinforcement learning
project. It now includes a custom Gymnasium traffic environment, starter DQN/DDQN
infrastructure, a fixed-timer baseline, metrics collection, tests, and a basic training
entrypoint.

## Implemented Files

- `configs/default.yaml`: default environment, agent, and training configuration.
- `src/traffic_rl/envs/traffic_env.py`: custom traffic simulator.
- `src/traffic_rl/envs/rewards.py`: reward functions.
- `src/traffic_rl/agents/networks.py`: PyTorch Q-network.
- `src/traffic_rl/agents/replay_buffer.py`: circular replay buffer.
- `src/traffic_rl/agents/dqn_agent.py`: DQN/DDQN agent.
- `src/traffic_rl/baselines/fixed_timer.py`: fixed-timer controller.
- `src/traffic_rl/evaluation/metrics.py`: metrics collector and export helpers.
- `src/traffic_rl/training/train.py`: training CLI.
- `tests/`: automated tests for the current implementation.

## Verification

- Installed dependencies into `.venv` with `uv`.
- Ran `pytest`: 9 tests passed.
- Ran `ruff check src tests`: all checks passed.
- Ran `uv pip check`: dependencies are compatible.
- Ran a two-episode DQN smoke training loop.

## Current Limitations

- The simulator is aggregate lane-level, not microscopic.
- Long training experiments have not been run yet.
- Evaluation plots and statistical comparisons are pending.
- PPO and dashboard work are pending.
- SUMO integration is planned as a later high-fidelity extension.

## Recommended Next Step

Implement the evaluation CLI and visualization pipeline, then run fixed-timer, DQN, and
DDQN across multiple seeds to produce resume-ready metrics and plots.

