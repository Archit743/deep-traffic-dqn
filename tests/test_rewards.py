import numpy as np
import pytest

from traffic_rl.envs.rewards import RewardContext, compute_reward


def context() -> RewardContext:
    return RewardContext(
        queue_lengths=np.array([4, 4, 2, 2, 1, 1, 0, 0], dtype=np.float64),
        previous_queue_lengths=np.array([5, 5, 2, 2, 1, 1, 0, 0], dtype=np.float64),
        waiting_time_delta=20.0,
        throughput_delta=3.0,
        active_phase=0,
        phase_lanes=(0, 1),
    )


def test_throughput_delay_reward_balances_flow_and_delay():
    reward = compute_reward(
        "throughput_delay",
        context(),
        throughput_weight=1.0,
        waiting_weight=0.1,
    )

    assert reward == pytest.approx(1.0)


def test_queue_delta_reward_is_positive_when_total_queue_shrinks():
    assert compute_reward("queue_delta", context()) == pytest.approx(2.0)


def test_unknown_reward_has_clear_error():
    with pytest.raises(ValueError, match="Unknown reward function"):
        compute_reward("missing", context())
