"""Task and synthetic-generator registries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from llmft.tasks.base import Task
from llmft.tasks.clinical import ClinicalExtractionTask
from llmft.tasks.generic import GenericTextTask

TASKS: dict[str, type[Task]] = {
    ClinicalExtractionTask.name: ClinicalExtractionTask,
    GenericTextTask.name: GenericTextTask,
}


def get_task(name: str) -> Task:
    try:
        return TASKS[name]()
    except KeyError:
        raise ValueError(f"unknown task {name!r}; available: {sorted(TASKS)}") from None


def get_generator(name: str) -> Callable[..., list[dict[str, Any]]]:
    if name == "clinical_notes":
        from llmft.tasks.clinical_synth import generate_clinical_notes

        return generate_clinical_notes
    raise ValueError(f"unknown synthetic generator {name!r}; available: ['clinical_notes']")


__all__ = ["TASKS", "Task", "get_generator", "get_task"]
