import numpy as np

from traffic_rl.envs import TrafficEnv, TrafficEnvConfig


def make_fast_env() -> TrafficEnv:
    config = TrafficEnvConfig(
        decision_interval_seconds=5,
        episode_length_seconds=25,
        yellow_phase_seconds=2,
        min_green_seconds=5,
        arrival_rates_per_minute={
            "north_through": 12.0,
            "south_through": 12.0,
            "east_through": 10.0,
            "west_through": 10.0,
            "north_left": 3.0,
            "south_left": 3.0,
            "east_left": 2.0,
            "west_left": 2.0,
        },
    )
    return TrafficEnv(config)


def test_reset_and_step_shapes_are_gymnasium_compatible():
    env = make_fast_env()
    observation, info = env.reset(seed=7)

    assert env.observation_space.contains(observation)
    assert observation.shape == env.observation_space.shape
    assert info["elapsed_seconds"] == 0

    next_observation, reward, terminated, truncated, step_info = env.step(1)

    assert env.observation_space.contains(next_observation)
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert step_info["elapsed_seconds"] == 5
    assert step_info["current_phase"] == 1
    assert step_info["phase_changed"] is True


def test_environment_is_reproducible_for_fixed_seed_and_actions():
    actions = [0, 1, 1, 2, 3]
    env_a = make_fast_env()
    env_b = make_fast_env()
    obs_a, _ = env_a.reset(seed=123)
    obs_b, _ = env_b.reset(seed=123)

    assert np.allclose(obs_a, obs_b)

    rewards_a = []
    rewards_b = []
    for action in actions:
        obs_a, reward_a, *_ = env_a.step(action)
        obs_b, reward_b, *_ = env_b.step(action)
        rewards_a.append(reward_a)
        rewards_b.append(reward_b)
        assert np.allclose(obs_a, obs_b)

    assert rewards_a == rewards_b


def test_episode_truncates_at_configured_length():
    env = make_fast_env()
    env.reset(seed=0)

    truncated = False
    for _ in range(5):
        _, _, _, truncated, _ = env.step(0)

    assert truncated is True

