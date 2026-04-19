import numpy as np

from traffic_rl.agents import DQNAgent, DQNConfig, ReplayBuffer


def test_replay_buffer_stores_and_samples_transitions():
    buffer = ReplayBuffer(capacity=8, state_dim=3, seed=42)
    for index in range(6):
        state = np.full(3, index, dtype=np.float32)
        buffer.add(state, index % 2, float(index), state + 1, done=False)

    batch = buffer.sample(4)

    assert len(buffer) == 6
    assert batch.states.shape == (4, 3)
    assert batch.actions.shape == (4,)
    assert batch.next_states.shape == (4, 3)


def test_dqn_agent_selects_actions_and_learns_from_batch():
    config = DQNConfig(
        batch_size=4,
        replay_buffer_size=16,
        target_update_frequency=10,
        hidden_sizes=(16,),
        epsilon_start=0.0,
        epsilon_end=0.0,
    )
    agent = DQNAgent(state_dim=5, action_dim=3, config=config, seed=123)

    state = np.zeros(5, dtype=np.float32)
    assert 0 <= agent.select_action(state, explore=False) < 3

    for index in range(8):
        transition_state = np.full(5, index / 10, dtype=np.float32)
        agent.store_transition(
            transition_state,
            action=index % 3,
            reward=1.0,
            next_state=transition_state + 0.1,
            done=False,
        )

    stats = agent.learn()

    assert stats is not None
    assert stats["loss"] >= 0.0
    assert "mean_q" in stats


def test_dqn_checkpoint_round_trip(tmp_path):
    config = DQNConfig(batch_size=2, replay_buffer_size=4, hidden_sizes=(8,))
    agent = DQNAgent(state_dim=4, action_dim=2, config=config, seed=9)
    checkpoint_path = tmp_path / "agent.pth"

    agent.save(checkpoint_path)
    loaded = DQNAgent.from_checkpoint(checkpoint_path, seed=9)

    assert loaded.state_dim == agent.state_dim
    assert loaded.action_dim == agent.action_dim
    assert loaded.config.hidden_sizes == agent.config.hidden_sizes
    assert loaded.select_action(np.zeros(4, dtype=np.float32), explore=False) in {0, 1}
