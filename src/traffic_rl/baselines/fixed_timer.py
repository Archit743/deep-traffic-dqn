"""Fixed-timer traffic signal baseline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FixedTimerPlan:
    """A repeating sequence of phase durations in seconds."""

    phase_durations: tuple[tuple[int, int], ...] = ((0, 30), (1, 30), (2, 15), (3, 15))

    @property
    def cycle_length(self) -> int:
        return sum(duration for _, duration in self.phase_durations)


class FixedTimerController:
    """Deterministic controller used as the non-RL benchmark."""

    def __init__(self, plan: FixedTimerPlan | None = None) -> None:
        self.plan = plan or FixedTimerPlan()

    def select_action(self, elapsed_seconds: int) -> int:
        cycle_position = elapsed_seconds % self.plan.cycle_length
        running_total = 0
        for phase, duration in self.plan.phase_durations:
            running_total += duration
            if cycle_position < running_total:
                return phase
        return self.plan.phase_durations[-1][0]

