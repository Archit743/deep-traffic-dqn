"""Deep Q-Network agent for discrete traffic signal control."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from traffic_rl.agents.networks import QNetwork
from traffic_rl.agents.replay_buffer import ReplayBuffer


@dataclass(slots=True)
class DQNConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    batch_size: int = 64
    replay_buffer_size: int = 100_000
    target_update_frequency: int = 500
    hidden_sizes: tuple[int, ...] = (128, 128)
    double_dqn: bool = False

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "DQNConfig":
        if values is None:
            return cls()
        normalized = dict(values)
        if "hidden_sizes" in normalized:
            normalized["hidden_sizes"] = tuple(normalized["hidden_sizes"])
        return cls(**normalized)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        return payload


class DQNAgent:
    """DQN/DDQN agent with target network and linear epsilon decay."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: DQNConfig | None = None,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.config = config or DQNConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed or 0)
        self.q_network = QNetwork(
            self.state_dim,
            self.action_dim,
            self.config.hidden_sizes,
        ).to(self.device)
        self.target_network = QNetwork(
            self.state_dim,
            self.action_dim,
            self.config.hidden_sizes,
        ).to(self.device)
        self.update_target_network()
        self.target_network.eval()

        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=self.config.learning_rate)
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(
            capacity=self.config.replay_buffer_size,
            state_dim=self.state_dim,
            seed=seed,
        )
        self.steps_done = 0
        self.learn_steps = 0

    @property
    def epsilon(self) -> float:
        decay_fraction = min(self.steps_done / max(self.config.epsilon_decay_steps, 1), 1.0)
        return self.config.epsilon_start + decay_fraction * (
            self.config.epsilon_end - self.config.epsilon_start
        )

    def select_action(self, state: np.ndarray, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(self.action_dim))
        else:
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            with torch.no_grad():
                action = int(torch.argmax(self.q_network(state_tensor), dim=1).item())

        if explore:
            self.steps_done += 1
        return action

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.add(state, action, reward, next_state, done)

    def learn(self) -> dict[str, float] | None:
        if len(self.replay_buffer) < self.config.batch_size:
            return None

        batch = self.replay_buffer.sample(self.config.batch_size)
        states = torch.as_tensor(batch.states, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch.actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor(batch.rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states = torch.as_tensor(batch.next_states, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(batch.dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        q_values = self.q_network(states).gather(1, actions)
        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = torch.argmax(self.q_network(next_states), dim=1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                next_q_values = self.target_network(next_states).max(dim=1, keepdim=True).values
            targets = rewards + self.config.gamma * next_q_values * (1.0 - dones)

        loss = self.loss_fn(q_values, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.config.target_update_frequency == 0:
            self.update_target_network()

        return {
            "loss": float(loss.item()),
            "epsilon": float(self.epsilon),
            "mean_q": float(q_values.detach().mean().item()),
            "mean_target_q": float(targets.detach().mean().item()),
        }

    def update_target_network(self) -> None:
        self.target_network.load_state_dict(self.q_network.state_dict())

    def save(self, path: str | Path) -> None:
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "config": self.config.to_dict(),
                "q_network": self.q_network.state_dict(),
                "target_network": self.target_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "steps_done": self.steps_done,
                "learn_steps": self.learn_steps,
            },
            checkpoint_path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint["target_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = int(checkpoint.get("steps_done", 0))
        self.learn_steps = int(checkpoint.get("learn_steps", 0))

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device | None = None,
        seed: int | None = None,
    ) -> "DQNAgent":
        checkpoint_path = Path(path)
        checkpoint = torch.load(checkpoint_path, map_location=device or "cpu", weights_only=False)
        config_payload = checkpoint.get("config")
        if isinstance(config_payload, DQNConfig):
            config = config_payload
        else:
            config = DQNConfig.from_mapping(config_payload)

        agent = cls(
            state_dim=int(checkpoint["state_dim"]),
            action_dim=int(checkpoint["action_dim"]),
            config=config,
            device=device,
            seed=seed,
        )
        agent.q_network.load_state_dict(checkpoint["q_network"])
        agent.target_network.load_state_dict(checkpoint["target_network"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        agent.steps_done = int(checkpoint.get("steps_done", 0))
        agent.learn_steps = int(checkpoint.get("learn_steps", 0))
        return agent
