"""Reward functions for the lane-level traffic environment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class RewardContext:
    """Metrics from one environment decision interval."""

    queue_lengths: np.ndarray
    previous_queue_lengths: np.ndarray
    waiting_time_delta: float
    throughput_delta: float
    active_phase: int
    phase_lanes: tuple[int, ...]


RewardFunction = Callable[..., float]


def negative_waiting_time(context: RewardContext, waiting_weight: float = 1.0, **_: float) -> float:
    """Penalize vehicle-seconds spent waiting during the current decision interval."""

    return -waiting_weight * context.waiting_time_delta


def queue_delta(context: RewardContext, **_: float) -> float:
    """Reward reductions in total queue length."""

    previous_queue = float(np.sum(context.previous_queue_lengths))
    current_queue = float(np.sum(context.queue_lengths))
    return previous_queue - current_queue


def throughput_delay(
    context: RewardContext,
    throughput_weight: float = 1.0,
    waiting_weight: float = 0.05,
    **_: float,
) -> float:
    """Balance vehicles cleared against aggregate waiting time."""

    return throughput_weight * context.throughput_delta - waiting_weight * context.waiting_time_delta


def pressure_based(context: RewardContext, **_: float) -> float:
    """Penalize directional imbalance in the aggregate lane queues."""

    north_south_through = float(context.queue_lengths[0] + context.queue_lengths[1])
    east_west_through = float(context.queue_lengths[2] + context.queue_lengths[3])
    north_south_left = float(context.queue_lengths[4] + context.queue_lengths[5])
    east_west_left = float(context.queue_lengths[6] + context.queue_lengths[7])
    return -(abs(north_south_through - east_west_through) + abs(north_south_left - east_west_left))


REWARD_FUNCTIONS: dict[str, RewardFunction] = {
    "negative_waiting_time": negative_waiting_time,
    "queue_delta": queue_delta,
    "throughput_delay": throughput_delay,
    "pressure_based": pressure_based,
}


def compute_reward(name: str, context: RewardContext, **kwargs: float) -> float:
    """Compute a named reward, raising a clear error for unknown names."""

    try:
        reward_fn = REWARD_FUNCTIONS[name]
    except KeyError as exc:
        available = ", ".join(sorted(REWARD_FUNCTIONS))
        raise ValueError(f"Unknown reward function '{name}'. Available: {available}") from exc
    return float(reward_fn(context, **kwargs))

