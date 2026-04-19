# Implementation Plan: Intelligent Traffic Signal Control with Deep RL

Last updated: 2026-04-16

## Progress Snapshot

| Phase | Scope | Status |
| --- | --- | --- |
| 0 | Project scaffold, uv setup, dependency metadata | Complete |
| 1 | Custom Gymnasium traffic environment and rewards | Complete |
| 2 | DQN agent, Q-network, replay buffer | Complete for starter DQN/DDQN |
| 3 | Fixed-timer baseline and metrics collection | Complete |
| 4 | Training loop, config, checkpoint/summary output | Basic version complete |
| 5 | Advanced algorithms | Double DQN target logic started; PPO pending |
| 6 | Evaluation and visualization | Pending |
| 7 | Dashboard | Pending |
| 8 | SUMO and multi-intersection extensions | Pending |

## Completed This Phase

- [x] Created `pyproject.toml` with runtime and development dependencies.
- [x] Added `requirements.txt` for editable development install.
- [x] Added project-local `uv.toml` cache configuration.
- [x] Added `configs/default.yaml` for environment, agent, and training settings.
- [x] Implemented `TrafficEnv` with Gymnasium reset/step API.
- [x] Implemented eight-lane state representation and four discrete phases.
- [x] Implemented Poisson arrivals, lane queues, queue discharge, throughput tracking,
      yellow clearance, and minimum green constraints.
- [x] Implemented normalized observations.
- [x] Implemented selectable reward functions.
- [x] Implemented PyTorch `QNetwork`.
- [x] Implemented NumPy-backed `ReplayBuffer`.
- [x] Implemented `DQNAgent` with target network, epsilon-greedy exploration, Huber loss,
      checkpoint save/load, and optional Double DQN targets.
- [x] Implemented `FixedTimerController`.
- [x] Implemented `MetricsCollector`.
- [x] Implemented a basic DQN/DDQN training CLI.
- [x] Added tests for environment dynamics, reward functions, replay buffer, DQN learning,
      baseline control, and metrics collection.
- [x] Verified tests, linting, dependency consistency, and a two-episode training smoke run.

## Verification Log

Commands run successfully:

```powershell
uv pip install --python .\.venv\Scripts\python.exe -e '.[dev]'
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check src tests
uv pip check --python .\.venv\Scripts\python.exe
.\.venv\Scripts\python.exe -c "from traffic_rl.training.train import load_config, train; c = load_config('configs/default.yaml'); c['training'].update({'total_episodes': 2, 'max_steps_per_episode': 5, 'warmup_steps': 0, 'checkpoint_frequency': 10}); train(c, agent_type='dqn', seed=11); print('smoke-ok')"
```

Observed result:

- `pytest`: 9 passed.
- `ruff`: all checks passed.
- `uv pip check`: all installed packages compatible.
- DQN smoke training produced a checkpoint and training summary.

## Phase 1 Details: Environment

Status: complete for the custom simulator.

Acceptance criteria:

- [x] Reset returns a normalized observation and info dictionary.
- [x] Step returns `(observation, reward, terminated, truncated, info)`.
- [x] Action space is discrete with four signal phases.
- [x] Observation space is a fixed-length normalized Box.
- [x] Episodes truncate at the configured simulation length.
- [x] Dynamics are reproducible for fixed seeds and action sequences.

Next hardening tasks:

- [ ] Add Gymnasium `check_env` validation test.
- [ ] Add configurable demand profiles such as balanced, rush-hour NS, rush-hour EW, and left-turn heavy.
- [ ] Add richer lane diagnostics to `info`, including per-lane arrivals and per-lane departures.
- [ ] Add a simple text or Matplotlib renderer for debugging.

## Phase 2 Details: DQN

Status: starter implementation complete.

Acceptance criteria:

- [x] Q-network supports dynamic state/action dimensions.
- [x] Replay buffer stores and samples transitions.
- [x] Agent can select actions, learn from a batch, and update target values.
- [x] Double DQN target computation is available through configuration.

Next hardening tasks:

- [ ] Add CartPole sanity-check script.
- [ ] Add gradient/weight-change test for learning updates.
- [ ] Add checkpoint round-trip test.
- [ ] Log action distribution and Q-value statistics during training.

## Phase 3 Details: Baseline and Metrics

Status: starter implementation complete.

Acceptance criteria:

- [x] Fixed-timer baseline runs through the same environment as RL agents.
- [x] Metrics collector records reward, queue, throughput, waiting time, and phase.
- [x] Episode summaries are available for downstream analysis.

Next hardening tasks:

- [ ] Add baseline evaluation CLI.
- [ ] Export multi-episode baseline metrics to CSV/JSON.
- [ ] Add confidence intervals over multiple seeds.

## Phase 4 Details: Training

Status: basic DQN/DDQN training loop complete.

Acceptance criteria:

- [x] YAML configuration controls environment, agent, and training settings.
- [x] CLI supports DQN and DDQN.
- [x] Checkpoints are saved.
- [x] Training summaries are written to `results/`.

Next hardening tasks:

- [ ] Add periodic evaluation during training.
- [ ] Add TensorBoard logging.
- [ ] Add moving-average reward curves.
- [ ] Add early stopping based on evaluation performance.
- [ ] Separate generated experiment runs by timestamp or run name.

## Upcoming Milestones

### Milestone A: Reproducible Experiments

- Run fixed-timer, DQN, and DDQN over at least five seeds.
- Save per-episode metrics for each controller.
- Produce a short experiment report with average wait time, throughput, and queue length.

### Milestone B: Visualization

- Plot reward convergence.
- Plot average waiting time and throughput comparisons.
- Plot queue length over time.
- Plot phase selection histograms.

### Milestone C: PPO

- Implement actor-critic network.
- Implement rollout buffer and GAE.
- Implement clipped PPO objective.
- Train PPO through the same environment and compare with DQN/DDQN.

### Milestone D: Demo Dashboard

- Build Streamlit dashboard for live simulation.
- Show current phase, queues, reward, throughput, and agent decisions.
- Add side-by-side fixed-timer vs RL playback.

### Milestone E: High-Fidelity Extension

- Add optional SUMO environment wrapper.
- Map SUMO lane detectors to the same observation contract.
- Compare whether policies learned in the custom simulator transfer to SUMO-like demand.

## Decision Points

1. Whether to prioritize a strong single-intersection benchmark before PPO.
2. Whether the dashboard should be Streamlit for speed or Flask for custom visuals.
3. Whether SUMO should be included before or after dashboard work.

Recommended order: finish DQN/DDQN evaluation first, then visualization, then PPO, then dashboard.

