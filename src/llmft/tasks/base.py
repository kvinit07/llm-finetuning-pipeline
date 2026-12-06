"""Task abstraction: how inputs are framed as chat messages and how model outputs are scored."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Task(ABC):
    name: str = "task"
    #: Metric used to rank runs on the leaderboard.
    headline_metric: str = "f1"
    system_prompt: str | None = None

    def format_user(self, text: str) -> str:
        return text

    def build_messages(self, input_text: str, target: str | None = None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": self.format_user(input_text)})
        if target is not None:
            messages.append({"role": "assistant", "content": target})
        return messages

    @abstractmethod
    def score(self, prediction: str, reference: str) -> dict[str, Any]:
        """Score one prediction against its reference completion."""

    @abstractmethod
    def aggregate(self, scores: list[dict[str, Any]]) -> dict[str, float]:
        """Reduce per-example scores to dataset-level metrics."""

    def label_stats(self, records: list[dict[str, Any]]) -> dict[str, Any]:
        """Optional task-specific statistics for the dataset card."""
        return {}
