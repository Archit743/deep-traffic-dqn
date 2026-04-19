import json

import pandas as pd

from traffic_rl.evaluation.evaluate import evaluate_controllers
from traffic_rl.evaluation.visualize import plot_evaluation_comparison, plot_training_curves


def small_config():
    return {
        "environment": {
            "decision_interval_seconds": 5,
            "episode_length_seconds": 25,
            "yellow_phase_seconds": 2,
            "min_green_seconds": 5,
            "arrival_rates_per_minute": {
                "north_through": 8.0,
                "south_through": 8.0,
                "east_through": 6.0,
                "west_through": 6.0,
                "north_left": 2.0,
                "south_left": 2.0,
                "east_left": 1.5,
                "west_left": 1.5,
            },
            "reward": {
                "type": "throughput_delay",
                "throughput_weight": 1.0,
                "waiting_weight": 0.05,
            },
        }
    }


def test_evaluate_fixed_controller_exports_metrics(tmp_path):
    metrics, summary = evaluate_controllers(
        config=small_config(),
        controllers=["fixed"],
        episodes=2,
        seed=3,
        output_dir=tmp_path,
    )

    assert set(metrics["controller"]) == {"fixed"}
    assert summary["fixed"]["episodes"] == 2.0
    assert (tmp_path / "episode_metrics.csv").exists()
    assert (tmp_path / "step_metrics.csv").exists()
    assert (tmp_path / "summary.json").exists()


def test_visualization_generates_expected_figures(tmp_path):
    evaluation_path = tmp_path / "episode_metrics.csv"
    pd.DataFrame(
        [
            {
                "controller": "fixed",
                "episode": 0,
                "total_reward": -10.0,
                "average_waiting_time": 4.0,
                "throughput": 7.0,
                "mean_queue_length": 2.0,
                "max_queue_length": 3.0,
            },
            {
                "controller": "dqn",
                "episode": 0,
                "total_reward": -7.0,
                "average_waiting_time": 3.0,
                "throughput": 8.0,
                "mean_queue_length": 1.5,
                "max_queue_length": 2.5,
            },
        ]
    ).to_csv(evaluation_path, index=False)

    training_path = tmp_path / "dqn_training_summary.json"
    training_path.write_text(
        json.dumps(
            [
                {
                    "episode": 0.0,
                    "total_reward": -12.0,
                    "average_waiting_time": 5.0,
                },
                {
                    "episode": 1.0,
                    "total_reward": -8.0,
                    "average_waiting_time": 3.5,
                },
            ]
        ),
        encoding="utf-8",
    )

    figures = []
    figures.extend(plot_evaluation_comparison(evaluation_path, tmp_path))
    figures.extend(plot_training_curves([training_path], tmp_path, window=2))

    assert figures
    assert all(path.exists() for path in figures)
