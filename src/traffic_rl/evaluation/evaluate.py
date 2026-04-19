"""Evaluate traffic signal controllers over repeated seeded episodes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from traffic_rl.agents import DQNAgent
from traffic_rl.baselines import FixedTimerController
from traffic_rl.envs import TrafficEnv, TrafficEnvConfig
from traffic_rl.evaluation.metrics import MetricsCollector
from traffic_rl.training.train import load_config


def run_fixed_timer_episode(
    config: TrafficEnvConfig,
    seed: int,
    max_steps: int | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = TrafficEnv(config)
    controller = FixedTimerController()
    _, _ = env.reset(seed=seed)
    collector = MetricsCollector()

    truncated = False
    steps = 0
    while not truncated and (max_steps is None or steps < max_steps):
        action = controller.select_action(env.elapsed_seconds)
        _, reward, _, truncated, info = env.step(action)
        collector.record(action, reward, info)
        steps += 1

    return collector.summary(), collector.records


def run_agent_episode(
    config: TrafficEnvConfig,
    agent: DQNAgent,
    seed: int,
    max_steps: int | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    env = TrafficEnv(config)
    state, _ = env.reset(seed=seed)
    collector = MetricsCollector()

    truncated = False
    steps = 0
    while not truncated and (max_steps is None or steps < max_steps):
        action = agent.select_action(state, explore=False)
        next_state, reward, _, truncated, info = env.step(action)
        collector.record(action, reward, info)
        state = next_state
        steps += 1

    return collector.summary(), collector.records


def summarize_by_controller(episode_metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    metric_columns = [
        "total_reward",
        "average_waiting_time",
        "throughput",
        "mean_queue_length",
        "max_queue_length",
    ]
    summary: dict[str, dict[str, float]] = {}
    for controller, frame in episode_metrics.groupby("controller"):
        controller_summary: dict[str, float] = {"episodes": float(len(frame))}
        for metric in metric_columns:
            controller_summary[f"{metric}_mean"] = float(frame[metric].mean())
            controller_summary[f"{metric}_std"] = float(frame[metric].std(ddof=0))
            controller_summary[f"{metric}_median"] = float(frame[metric].median())
        summary[str(controller)] = controller_summary
    return summary


def evaluate_controllers(
    config: dict[str, Any],
    controllers: Iterable[str],
    episodes: int,
    seed: int,
    output_dir: str | Path,
    checkpoints: dict[str, str | Path | None] | None = None,
    max_steps: int | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    env_config = TrafficEnvConfig.from_mapping(config.get("environment"))
    checkpoints = checkpoints or {}
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    episode_rows: list[dict[str, float | int | str]] = []
    step_rows: list[dict[str, Any]] = []

    loaded_agents: dict[str, DQNAgent] = {}
    for controller in controllers:
        if controller in {"dqn", "ddqn"}:
            checkpoint = checkpoints.get(controller)
            if checkpoint is None:
                raise ValueError(f"Controller '{controller}' requires a checkpoint path.")
            agent = DQNAgent.from_checkpoint(checkpoint, seed=seed)
            agent.config.double_dqn = controller == "ddqn"
            loaded_agents[controller] = agent

    for controller in controllers:
        for episode_index in range(episodes):
            episode_seed = seed + episode_index
            if controller == "fixed":
                summary, records = run_fixed_timer_episode(env_config, episode_seed, max_steps=max_steps)
            elif controller in loaded_agents:
                summary, records = run_agent_episode(
                    env_config,
                    loaded_agents[controller],
                    episode_seed,
                    max_steps=max_steps,
                )
            else:
                raise ValueError(f"Unknown controller '{controller}'.")

            episode_row: dict[str, float | int | str] = {
                "controller": controller,
                "episode": episode_index,
                "seed": episode_seed,
            }
            episode_row.update(summary)
            episode_rows.append(episode_row)

            for record in records:
                step_record = dict(record)
                step_record["controller"] = controller
                step_record["episode"] = episode_index
                step_record["seed"] = episode_seed
                step_rows.append(step_record)

    episode_metrics = pd.DataFrame(episode_rows)
    step_metrics = pd.DataFrame(step_rows)
    summary = summarize_by_controller(episode_metrics)

    episode_metrics.to_csv(output_path / "episode_metrics.csv", index=False)
    step_metrics.to_csv(output_path / "step_metrics.csv", index=False)
    (output_path / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return episode_metrics, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate traffic signal controllers.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--controllers",
        default="fixed",
        help="Comma-separated controllers: fixed,dqn,ddqn.",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results/evaluation")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dqn-checkpoint", default=None)
    parser.add_argument("--ddqn-checkpoint", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    controllers = [item.strip() for item in args.controllers.split(",") if item.strip()]
    _, summary = evaluate_controllers(
        config=config,
        controllers=controllers,
        episodes=args.episodes,
        seed=args.seed,
        output_dir=args.output_dir,
        checkpoints={"dqn": args.dqn_checkpoint, "ddqn": args.ddqn_checkpoint},
        max_steps=args.max_steps,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

