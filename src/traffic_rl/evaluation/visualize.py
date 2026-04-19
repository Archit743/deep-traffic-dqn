"""Plot training and evaluation outputs for traffic RL experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


PLOT_STYLE = {
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": 180,
}


def _controller_from_training_path(path: Path) -> str:
    name = path.stem.replace("_training_summary", "")
    return name.upper() if name else "TRAINING"


def moving_average(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=max(window, 1), min_periods=1).mean()


def plot_training_curves(
    training_summary_paths: list[str | Path],
    output_dir: str | Path,
    window: int = 10,
) -> list[Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    if not training_summary_paths:
        return generated

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

        for summary_path_value in training_summary_paths:
            summary_path = Path(summary_path_value)
            if not summary_path.exists():
                continue
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            frame = pd.DataFrame(payload)
            if frame.empty:
                continue

            label = _controller_from_training_path(summary_path)
            axes[0].plot(
                frame["episode"],
                moving_average(frame["total_reward"], window),
                label=f"{label} reward",
                linewidth=2,
            )
            axes[1].plot(
                frame["episode"],
                moving_average(frame["average_waiting_time"], window),
                label=f"{label} wait",
                linewidth=2,
            )

        axes[0].set_title("Training Reward")
        axes[0].set_ylabel("Moving average reward")
        axes[1].set_title("Average Waiting Time")
        axes[1].set_xlabel("Episode")
        axes[1].set_ylabel("Seconds per vehicle")
        for axis in axes:
            axis.legend()
        fig.tight_layout()

        figure_path = output_path / "training_curves.png"
        fig.savefig(figure_path)
        plt.close(fig)
        generated.append(figure_path)

    return generated


def plot_evaluation_comparison(
    episode_metrics_path: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    metrics_path = Path(episode_metrics_path)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    if not metrics_path.exists():
        return []

    frame = pd.read_csv(metrics_path)
    if frame.empty:
        return []

    metrics = [
        ("average_waiting_time", "Average Waiting Time", "Seconds per vehicle"),
        ("throughput", "Throughput", "Vehicles cleared"),
        ("total_reward", "Total Reward", "Episode reward"),
        ("mean_queue_length", "Mean Queue Length", "Vehicles"),
    ]
    generated: list[Path] = []

    with plt.rc_context(PLOT_STYLE):
        for metric, title, ylabel in metrics:
            aggregate = frame.groupby("controller")[metric].agg(["mean", "std"]).reset_index()
            fig, axis = plt.subplots(figsize=(8, 5))
            axis.bar(
                aggregate["controller"],
                aggregate["mean"],
                yerr=aggregate["std"].fillna(0.0),
                capsize=5,
                color=["#2ca58d", "#5b8def", "#f2b134", "#d95d39"][: len(aggregate)],
            )
            axis.set_title(title)
            axis.set_xlabel("Controller")
            axis.set_ylabel(ylabel)
            fig.tight_layout()

            figure_path = output_path / f"{metric}_comparison.png"
            fig.savefig(figure_path)
            plt.close(fig)
            generated.append(figure_path)

    return generated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate traffic RL plots.")
    parser.add_argument(
        "--evaluation",
        default="results/evaluation/episode_metrics.csv",
        help="Path to evaluation episode metrics CSV.",
    )
    parser.add_argument(
        "--training",
        nargs="*",
        default=[],
        help="One or more training summary JSON files.",
    )
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--window", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generated = []
    generated.extend(plot_evaluation_comparison(args.evaluation, args.output_dir))
    generated.extend(plot_training_curves(args.training, args.output_dir, window=args.window))
    if generated:
        print("Generated figures:")
        for path in generated:
            print(f"- {path}")
    else:
        print("No figures generated. Check that input files exist and contain rows.")


if __name__ == "__main__":
    main()

