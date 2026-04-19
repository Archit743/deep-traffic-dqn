"""Streamlit dashboard for watching a traffic RL agent learn live."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from traffic_rl.agents import DQNAgent, DQNConfig
from traffic_rl.envs import LANE_NAMES, PHASE_NAMES, TrafficEnv, TrafficEnvConfig
from traffic_rl.evaluation.metrics import MetricsCollector
from traffic_rl.training.train import load_config


def draw_intersection(info: dict[str, Any] | None) -> plt.Figure:
    fig, axis = plt.subplots(figsize=(6, 5))
    axis.set_xlim(-5, 5)
    axis.set_ylim(-4, 4)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_facecolor("#f8faf8")

    axis.add_patch(plt.Rectangle((-1.1, -4), 2.2, 8, color="#d7dee2", zorder=0))
    axis.add_patch(plt.Rectangle((-5, -1.1), 10, 2.2, color="#d7dee2", zorder=0))
    axis.add_patch(plt.Rectangle((-1.1, -1.1), 2.2, 2.2, color="#b8c3c9", zorder=1))

    if info is None:
        phase = 0
        queues = np.zeros(len(LANE_NAMES), dtype=float)
    else:
        phase = int(info["current_phase"])
        queues = np.asarray(info["queue_lengths"], dtype=float)

    signal_positions = {
        0: [(-0.45, 1.55), (0.45, -1.55)],
        1: [(-1.55, -0.45), (1.55, 0.45)],
        2: [(-0.85, 1.55), (0.85, -1.55)],
        3: [(-1.55, 0.85), (1.55, -0.85)],
    }
    for signal_phase, positions in signal_positions.items():
        color = "#2ca58d" if signal_phase == phase else "#cf3f3f"
        for x, y in positions:
            axis.add_patch(plt.Circle((x, y), 0.16, color=color, zorder=3))

    queue_annotations = [
        ("N", queues[0], 0, 3.25),
        ("S", queues[1], 0, -3.25),
        ("E", queues[2], 3.7, 0),
        ("W", queues[3], -3.7, 0),
        ("NL", queues[4], -1.7, 2.35),
        ("SL", queues[5], 1.7, -2.35),
        ("EL", queues[6], 2.35, 1.7),
        ("WL", queues[7], -2.35, -1.7),
    ]
    for label, queue, x, y in queue_annotations:
        axis.text(
            x,
            y,
            f"{label}\n{queue:.1f}",
            ha="center",
            va="center",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ffffff", "edgecolor": "#9aa6ac"},
        )

    phase_name = PHASE_NAMES[phase].replace("_", " ").title()
    axis.text(0, 0, phase_name, ha="center", va="center", fontsize=10, weight="bold")
    return fig


def build_queue_frame(info: dict[str, Any] | None) -> pd.DataFrame:
    if info is None:
        queues = np.zeros(len(LANE_NAMES), dtype=float)
    else:
        queues = np.asarray(info["queue_lengths"], dtype=float)
    return pd.DataFrame({"lane": LANE_NAMES, "queue": queues})


def run_live_training(
    config: dict[str, Any],
    agent_type: str,
    total_episodes: int,
    max_steps_per_episode: int,
    warmup_steps: int,
    seed: int,
    demand_scale: float,
    update_delay: float,
    save_best: bool,
) -> None:
    env_config = TrafficEnvConfig.from_mapping(config.get("environment"))
    env_config.episode_length_seconds = (
        env_config.decision_interval_seconds * max_steps_per_episode
    )

    agent_config = DQNConfig.from_mapping(config.get("agent"))
    agent_config.double_dqn = agent_type == "ddqn"
    agent_config.batch_size = min(agent_config.batch_size, 64)

    env = TrafficEnv(env_config)
    agent = DQNAgent(
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.n),
        config=agent_config,
        seed=seed,
    )

    headline = st.empty()
    metrics_slot = st.empty()
    progress_slot = st.empty()
    chart_slot = st.empty()
    columns = st.columns([1.1, 1.0])
    intersection_slot = columns[0].empty()
    queue_slot = columns[1].empty()
    table_slot = st.empty()

    history: list[dict[str, float]] = []
    best_reward = -np.inf
    best_episode = 0
    global_steps = 0
    last_info: dict[str, Any] | None = None

    for episode in range(total_episodes):
        state, _ = env.reset(seed=seed + episode, options={"demand_scale": demand_scale})
        collector = MetricsCollector()
        last_loss = None

        for _ in range(max_steps_per_episode):
            if global_steps < warmup_steps:
                action = int(agent.rng.integers(env.action_space.n))
            else:
                action = agent.select_action(state, explore=True)

            next_state, reward, _, truncated, info = env.step(action)
            done = truncated
            agent.store_transition(state, action, reward, next_state, done)

            if global_steps >= warmup_steps:
                last_loss = agent.learn()

            collector.record(action, reward, info)
            state = next_state
            last_info = info
            global_steps += 1

            if done:
                break

        summary = collector.summary()
        summary["episode"] = float(episode + 1)
        summary["epsilon"] = float(agent.epsilon)
        summary["loss"] = float(last_loss["loss"]) if last_loss else 0.0
        history.append(summary)

        if summary["total_reward"] > best_reward:
            best_reward = float(summary["total_reward"])
            best_episode = episode + 1
            if save_best:
                checkpoint_name = f"{agent_type}_dashboard_best.pth"
                agent.save(Path("checkpoints") / checkpoint_name)

        frame = pd.DataFrame(history)
        frame["rolling_reward"] = frame["total_reward"].rolling(5, min_periods=1).mean()
        frame["rolling_wait"] = frame["average_waiting_time"].rolling(5, min_periods=1).mean()

        headline.subheader(f"Episode {episode + 1} of {total_episodes}")
        with metrics_slot.container():
            metric_columns = st.columns(5)
            metric_columns[0].metric(
                "Best Reward",
                f"{best_reward:.2f}",
                delta=f"episode {best_episode}",
            )
            metric_columns[1].metric("Latest Reward", f"{summary['total_reward']:.2f}")
            metric_columns[2].metric(
                "Average Wait",
                f"{summary['average_waiting_time']:.2f}s",
            )
            metric_columns[3].metric("Throughput", f"{summary['throughput']:.1f}")
            metric_columns[4].metric("Epsilon", f"{summary['epsilon']:.3f}")
        progress_slot.progress((episode + 1) / total_episodes)

        chart_slot.line_chart(
            frame.set_index("episode")[
                ["total_reward", "rolling_reward", "average_waiting_time", "rolling_wait"]
            ]
        )

        fig = draw_intersection(last_info)
        intersection_slot.pyplot(fig, clear_figure=True)
        plt.close(fig)

        queue_frame = build_queue_frame(last_info).set_index("lane")
        queue_slot.bar_chart(queue_frame)
        table_slot.dataframe(frame.tail(10), use_container_width=True, hide_index=True)

        if update_delay > 0:
            time.sleep(update_delay)


def streamlit_main() -> None:
    st.set_page_config(page_title="Traffic RL Live Lab", layout="wide")
    st.title("Traffic RL Live Lab")
    st.caption("Watch a DQN controller learn signal timing from simulated traffic episodes.")

    with st.sidebar:
        st.header("Run Settings")
        config_path = st.text_input("Config path", "configs/default.yaml")
        agent_type = st.selectbox("Agent", ["dqn", "ddqn"], index=0).lower()
        total_episodes = st.slider("Episodes", min_value=5, max_value=200, value=30, step=5)
        max_steps = st.slider("Steps per episode", min_value=10, max_value=200, value=60, step=10)
        warmup_steps = st.slider("Warmup steps", min_value=0, max_value=2000, value=100, step=50)
        seed = st.number_input("Seed", min_value=0, value=42, step=1)
        demand_scale = st.slider("Demand scale", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
        update_delay = st.slider(
            "Episode update delay",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
        )
        save_best = st.checkbox("Save best dashboard checkpoint", value=False)
        run_clicked = st.button("Run Live Training", type="primary")

    st.info(
        "The chart updates after each training episode. Reward should trend upward when the "
        "agent discovers phase choices that reduce queues and waiting time."
    )

    if run_clicked:
        try:
            config = load_config(config_path)
        except FileNotFoundError:
            st.error(f"Config file not found: {config_path}")
            return
        run_live_training(
            config=config,
            agent_type=agent_type,
            total_episodes=total_episodes,
            max_steps_per_episode=max_steps,
            warmup_steps=warmup_steps,
            seed=int(seed),
            demand_scale=float(demand_scale),
            update_delay=float(update_delay),
            save_best=save_best,
        )
        st.success("Live training run complete.")
    else:
        st.pyplot(draw_intersection(None), clear_figure=True)


def main() -> None:
    from streamlit.web import cli as streamlit_cli

    app_path = Path(__file__).resolve()
    sys.argv = ["streamlit", "run", str(app_path), "--server.headless=true"]
    raise SystemExit(streamlit_cli.main())


if __name__ == "__main__":
    streamlit_main()
