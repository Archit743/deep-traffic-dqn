# Project Description: Intelligent Traffic Signal Control with Deep RL

## Problem Statement

Fixed-timer traffic signals cannot react to live congestion. They may give green time to
empty approaches while queues grow elsewhere, which increases delay, fuel use, and driver
frustration. This project asks whether a reinforcement learning controller can learn a
better phase-selection policy from simulation.

## MDP Formulation

The intersection is modeled as a Markov Decision Process.

| MDP Element | Project Definition |
| --- | --- |
| State | Normalized lane vehicle counts, queue lengths, cumulative lane wait times, and current signal phase. |
| Action | Select one of four signal phases. |
| Reward | Penalize delay and/or queue buildup while rewarding throughput. |
| Transition | Simulated vehicle arrivals, queue discharge, yellow clearance, and phase timing constraints. |
| Policy | A DQN or Double DQN network maps observations to signal phase decisions. |

## Implemented Simulator

The first implementation uses a fast aggregate simulator rather than a microscopic vehicle
simulator. Each lane stores a queue length and accumulated waiting time. At every simulated
second:

1. Vehicles arrive according to lane-specific Poisson rates.
2. Green lanes discharge vehicles at a configurable saturation rate.
3. Red lanes continue accumulating queue delay.
4. Yellow clearance is applied when the selected phase changes.
5. The environment updates throughput, waiting time, queue length, and reward metrics.

This design is intentionally lightweight so many experiments can run quickly on a laptop.
SUMO remains a later high-fidelity extension.

## Learning Algorithm

The starter agent is a Deep Q-Network implemented in PyTorch.

- Multilayer perceptron Q-network with configurable hidden sizes.
- Target network for stable Bellman targets.
- Experience replay buffer with NumPy-backed circular storage.
- Epsilon-greedy exploration with linear decay.
- Huber loss and Adam optimizer.
- Optional Double DQN target computation to reduce overestimation bias.

The Bellman target for standard DQN is:

```text
y = r + gamma * max_a Q_target(s_next, a) * (1 - done)
```

For Double DQN, the online network selects the next action while the target network
evaluates it.

## Baseline and Metrics

A fixed-timer controller provides the first comparison point. It cycles through signal
phases with deterministic durations and runs through the same environment interface as the
RL agent.

The metrics collector records:

- Per-step reward.
- Queue sum and maximum queue.
- Throughput.
- Average waiting time.
- Total waiting time.
- Selected phase.

These metrics are enough to support the next evaluation phase: multi-seed comparisons
between fixed timer, DQN, and Double DQN.

## Resume Value

This project is designed to show practical AI/ML engineering, not just model usage.

- RL environment design from an applied systems problem.
- MDP formulation and reward shaping.
- PyTorch model implementation.
- Off-policy learning with replay and target networks.
- Baseline benchmarking mindset.
- Reproducible configuration with YAML.
- Automated tests for environment dynamics, rewards, agents, and metrics.
- Clear roadmap toward experiments, visualization, PPO, SUMO, and dashboard delivery.

## Known Limitations

- The current simulator is aggregate lane-level, not microscopic.
- Vehicle movement is represented as queue discharge, not continuous car-following.
- Long training runs and statistical evaluation have not yet been completed.
- PPO, visualization scripts, dashboard, and SUMO integration are planned but pending.

These limitations are deliberate for Phase 1: the first priority is a correct, fast,
testable RL loop that can support iterative experiments.

