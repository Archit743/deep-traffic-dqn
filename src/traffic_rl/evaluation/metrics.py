"""Metrics collection and export helpers."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class MetricsCollector:
    """Collect per-step traffic metrics and aggregate episode summaries."""

    records: list[dict[str, Any]] = field(default_factory=list)
    total_reward: float = 0.0

    def record(self, action: int, reward: float, info: dict[str, Any]) -> None:
        queue_lengths = np.asarray(info["queue_lengths"], dtype=np.float64)
        self.total_reward += float(reward)
        self.records.append(
            {
                "step": len(self.records),
                "elapsed_seconds": int(info["elapsed_seconds"]),
                "action": int(action),
                "phase": int(info["current_phase"]),
                "reward": float(reward),
                "queue_sum": float(np.sum(queue_lengths)),
                "queue_max": float(np.max(queue_lengths)),
                "throughput": float(info["total_throughput"]),
                "average_waiting_time": float(info["average_waiting_time"]),
                "total_waiting_time": float(info["total_waiting_time"]),
            }
        )

    def summary(self) -> dict[str, float]:
        if not self.records:
            return {
                "steps": 0.0,
                "total_reward": 0.0,
                "average_waiting_time": 0.0,
                "throughput": 0.0,
                "mean_queue_length": 0.0,
                "max_queue_length": 0.0,
            }

        final_record = self.records[-1]
        return {
            "steps": float(len(self.records)),
            "total_reward": float(self.total_reward),
            "average_waiting_time": float(final_record["average_waiting_time"]),
            "throughput": float(final_record["throughput"]),
            "mean_queue_length": float(np.mean([record["queue_sum"] for record in self.records])),
            "max_queue_length": float(max(record["queue_max"] for record in self.records)),
        }

    def export_csv(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(self.records[0].keys()) if self.records else ["step"]
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.records)

    def export_json(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": self.summary(), "records": self.records}
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

