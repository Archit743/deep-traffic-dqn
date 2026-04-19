"""Command line training loop for the custom traffic environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tqdm import trange

from traffic_rl.agents import DQNAgent, DQNConfig
from traffic_rl.envs import TrafficEnv, TrafficEnvConfig
from traffic_rl.evaluation.metrics import MetricsCollector


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file) or {}


def train(config: dict[str, Any], agent_type: str = "dqn", seed: int | None = None) -> list[dict[str, float]]:
    project_seed = int(seed if seed is not None else config.get("project", {}).get("seed", 42))
    env_config = TrafficEnvConfig.from_mapping(config.get("environment"))
    env = TrafficEnv(env_config)

    agent_config = DQNConfig.from_mapping(config.get("agent"))
    if agent_type == "ddqn":
        agent_config.double_dqn = True
    elif agent_type != "dqn":
        raise ValueError("This trainer currently supports 'dqn' and 'ddqn'.")

    state_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.n)
    agent = DQNAgent(state_dim, action_dim, config=agent_config, seed=project_seed)

    training_config = config.get("training", {})
    total_episodes = int(training_config.get("total_episodes", 100))
    max_steps_per_episode = int(training_config.get("max_steps_per_episode", 120))
    warmup_steps = int(training_config.get("warmup_steps", 1000))
    checkpoint_frequency = int(training_config.get("checkpoint_frequency", 25))
    output_dir = Path(training_config.get("output_dir", "results"))
    checkpoint_dir = Path("checkpoints")

    episode_summaries: list[dict[str, float]] = []
    global_steps = 0
    best_reward = -np.inf

    for episode in trange(total_episodes, desc=f"Training {agent_type.upper()}"):
        state, _ = env.reset(seed=project_seed + episode)
        collector = MetricsCollector()
        last_loss = None

        for _ in range(max_steps_per_episode):
            if global_steps < warmup_steps:
                action = int(agent.rng.integers(action_dim))
            else:
                action = agent.select_action(state, explore=True)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            agent.store_transition(state, action, reward, next_state, done)

            if global_steps >= warmup_steps:
                last_loss = agent.learn()

            collector.record(action, reward, info)
            state = next_state
            global_steps += 1

            if done:
                break

        summary = collector.summary()
        summary["episode"] = float(episode)
        summary["epsilon"] = float(agent.epsilon)
        summary["loss"] = float(last_loss["loss"]) if last_loss else 0.0
        episode_summaries.append(summary)

        if summary["total_reward"] > best_reward:
            best_reward = summary["total_reward"]
            agent.save(checkpoint_dir / f"{agent_type}_best.pth")

        if (episode + 1) % checkpoint_frequency == 0:
            agent.save(checkpoint_dir / f"{agent_type}_episode_{episode + 1}.pth")

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{agent_type}_training_summary.json"
    metrics_path.write_text(json.dumps(episode_summaries, indent=2), encoding="utf-8")
    return episode_summaries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a traffic signal RL agent.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--agent", choices=["dqn", "ddqn"], default="dqn")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    train(config, agent_type=args.agent, seed=args.seed)


if __name__ == "__main__":
    main()
