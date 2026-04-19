"""Fast custom traffic signal environment with a Gymnasium-compatible API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from traffic_rl.envs.rewards import RewardContext, compute_reward


LANE_NAMES: tuple[str, ...] = (
    "north_through",
    "south_through",
    "east_through",
    "west_through",
    "north_left",
    "south_left",
    "east_left",
    "west_left",
)

PHASE_NAMES: tuple[str, ...] = (
    "north_south_through",
    "east_west_through",
    "north_south_left",
    "east_west_left",
)

PHASE_TO_LANES: dict[int, tuple[int, ...]] = {
    0: (0, 1),
    1: (2, 3),
    2: (4, 5),
    3: (6, 7),
}


@dataclass(slots=True)
class TrafficEnvConfig:
    """Configuration for the aggregate single-intersection simulator."""

    decision_interval_seconds: int = 5
    episode_length_seconds: int = 600
    yellow_phase_seconds: int = 3
    min_green_seconds: int = 10
    arrival_rates_per_minute: dict[str, float] = field(
        default_factory=lambda: {
            "north_through": 8.0,
            "south_through": 8.0,
            "east_through": 6.0,
            "west_through": 6.0,
            "north_left": 2.0,
            "south_left": 2.0,
            "east_left": 1.5,
            "west_left": 1.5,
        }
    )
    discharge_rate_per_second: float = 0.5
    max_queue_length: float = 40.0
    max_wait_time: float = 600.0
    reward_type: str = "throughput_delay"
    throughput_weight: float = 1.0
    waiting_weight: float = 0.05

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "TrafficEnvConfig":
        """Build a config from a YAML-friendly mapping."""

        if values is None:
            return cls()

        reward_values = dict(values.get("reward", {}))
        flat_values = {key: value for key, value in values.items() if key != "reward"}
        if "type" in reward_values:
            flat_values["reward_type"] = reward_values["type"]
        if "throughput_weight" in reward_values:
            flat_values["throughput_weight"] = reward_values["throughput_weight"]
        if "waiting_weight" in reward_values:
            flat_values["waiting_weight"] = reward_values["waiting_weight"]
        return cls(**flat_values)


class TrafficEnv(gym.Env[np.ndarray, int]):
    """Lane-level traffic simulator for fast RL experimentation.

    The environment tracks eight aggregate lanes: four through lanes and four left-turn
    lanes. Actions select one of four signal phases. Each decision step simulates several
    one-second traffic updates, including Poisson arrivals, queue discharge for green
    lanes, yellow clearance on phase changes, queueing delay, and throughput.
    """

    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    def __init__(self, config: TrafficEnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.config = config or TrafficEnvConfig()
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(len(PHASE_NAMES))
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(len(LANE_NAMES) * 3 + len(PHASE_NAMES),),
            dtype=np.float32,
        )

        self._arrival_rates_per_second = self._build_arrival_rate_array()
        self._queue_lengths = np.zeros(len(LANE_NAMES), dtype=np.float64)
        self._lane_wait_times = np.zeros(len(LANE_NAMES), dtype=np.float64)
        self._elapsed_seconds = 0
        self._current_phase = 0
        self._time_since_phase_change = self.config.min_green_seconds
        self._total_arrivals = 0.0
        self._total_throughput = 0.0
        self._total_waiting_time = 0.0
        self._demand_scale = 1.0

    @property
    def elapsed_seconds(self) -> int:
        return self._elapsed_seconds

    @property
    def current_phase(self) -> int:
        return self._current_phase

    @property
    def queue_lengths(self) -> np.ndarray:
        return self._queue_lengths.copy()

    @property
    def total_throughput(self) -> float:
        return self._total_throughput

    @property
    def total_waiting_time(self) -> float:
        return self._total_waiting_time

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}

        self._queue_lengths = np.zeros(len(LANE_NAMES), dtype=np.float64)
        self._lane_wait_times = np.zeros(len(LANE_NAMES), dtype=np.float64)
        self._elapsed_seconds = 0
        self._current_phase = int(options.get("initial_phase", 0))
        self._time_since_phase_change = self.config.min_green_seconds
        self._total_arrivals = 0.0
        self._total_throughput = 0.0
        self._total_waiting_time = 0.0
        self._demand_scale = float(options.get("demand_scale", 1.0))

        observation = self._get_observation()
        return observation, self._get_info()

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action!r} is outside {self.action_space}.")

        requested_phase = int(action)
        previous_queue_lengths = self._queue_lengths.copy()
        previous_throughput = self._total_throughput
        previous_waiting_time = self._total_waiting_time
        phase_changed = False

        remaining_seconds = self.config.decision_interval_seconds
        can_change = (
            requested_phase != self._current_phase
            and self._time_since_phase_change >= self.config.min_green_seconds
        )

        if can_change:
            yellow_seconds = min(self.config.yellow_phase_seconds, remaining_seconds)
            self._simulate_seconds(yellow_seconds, green_lanes=())
            remaining_seconds -= yellow_seconds
            self._current_phase = requested_phase
            self._time_since_phase_change = 0
            phase_changed = True

        if remaining_seconds > 0:
            green_lanes = PHASE_TO_LANES[self._current_phase]
            self._simulate_seconds(remaining_seconds, green_lanes=green_lanes)

        waiting_delta = self._total_waiting_time - previous_waiting_time
        throughput_delta = self._total_throughput - previous_throughput
        context = RewardContext(
            queue_lengths=self._queue_lengths.copy(),
            previous_queue_lengths=previous_queue_lengths,
            waiting_time_delta=waiting_delta,
            throughput_delta=throughput_delta,
            active_phase=self._current_phase,
            phase_lanes=PHASE_TO_LANES[self._current_phase],
        )
        reward = compute_reward(
            self.config.reward_type,
            context,
            throughput_weight=self.config.throughput_weight,
            waiting_weight=self.config.waiting_weight,
        )

        truncated = self._elapsed_seconds >= self.config.episode_length_seconds
        info = self._get_info()
        info.update(
            {
                "requested_phase": requested_phase,
                "phase_changed": phase_changed,
                "waiting_time_delta": waiting_delta,
                "throughput_delta": throughput_delta,
            }
        )
        return self._get_observation(), reward, False, truncated, info

    def render(self) -> str | None:
        queue_text = ", ".join(
            f"{lane}={queue:.1f}" for lane, queue in zip(LANE_NAMES, self._queue_lengths)
        )
        output = (
            f"t={self._elapsed_seconds}s "
            f"phase={PHASE_NAMES[self._current_phase]} "
            f"throughput={self._total_throughput:.1f} "
            f"queues=[{queue_text}]"
        )
        if self.render_mode == "human":
            print(output)
            return None
        return output

    def _build_arrival_rate_array(self) -> np.ndarray:
        rates = [
            float(self.config.arrival_rates_per_minute.get(lane_name, 0.0)) / 60.0
            for lane_name in LANE_NAMES
        ]
        return np.asarray(rates, dtype=np.float64)

    def _simulate_seconds(self, seconds: int, green_lanes: tuple[int, ...]) -> None:
        for _ in range(seconds):
            if self._elapsed_seconds >= self.config.episode_length_seconds:
                return
            self._simulate_one_second(green_lanes)

    def _simulate_one_second(self, green_lanes: tuple[int, ...]) -> None:
        arrivals = self.np_random.poisson(self._arrival_rates_per_second * self._demand_scale)
        self._queue_lengths += arrivals
        self._total_arrivals += float(np.sum(arrivals))

        if green_lanes:
            green_indices = np.asarray(green_lanes, dtype=np.int64)
            discharge_capacity = np.full(
                len(green_indices),
                self.config.discharge_rate_per_second,
                dtype=np.float64,
            )
            cleared = np.minimum(self._queue_lengths[green_indices], discharge_capacity)
            self._queue_lengths[green_indices] -= cleared
            self._total_throughput += float(np.sum(cleared))

        waiting_increment = float(np.sum(self._queue_lengths))
        self._lane_wait_times += self._queue_lengths
        self._total_waiting_time += waiting_increment
        self._elapsed_seconds += 1
        self._time_since_phase_change += 1

    def _get_observation(self) -> np.ndarray:
        queue_norm = np.clip(self._queue_lengths / self.config.max_queue_length, 0.0, 1.0)
        vehicle_count_norm = queue_norm.copy()
        waiting_norm = np.clip(self._lane_wait_times / self.config.max_wait_time, 0.0, 1.0)

        phase_one_hot = np.zeros(len(PHASE_NAMES), dtype=np.float64)
        phase_one_hot[self._current_phase] = 1.0

        observation = np.concatenate(
            [vehicle_count_norm, queue_norm, waiting_norm, phase_one_hot]
        ).astype(np.float32)
        return observation

    def _get_info(self) -> dict[str, Any]:
        average_waiting_time = self._total_waiting_time / max(self._total_arrivals, 1.0)
        return {
            "elapsed_seconds": self._elapsed_seconds,
            "current_phase": self._current_phase,
            "current_phase_name": PHASE_NAMES[self._current_phase],
            "queue_lengths": self._queue_lengths.copy(),
            "lane_wait_times": self._lane_wait_times.copy(),
            "total_arrivals": self._total_arrivals,
            "total_throughput": self._total_throughput,
            "total_waiting_time": self._total_waiting_time,
            "average_waiting_time": average_waiting_time,
        }

