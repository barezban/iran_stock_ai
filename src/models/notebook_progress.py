"""Compact notebook dashboard for model-training progress events."""
from __future__ import annotations

from src.utils.notebook_progress import PublicationNotebookProgressReporter
from src.utils.progress import ProgressEvent


class TrainingNotebookProgressReporter(PublicationNotebookProgressReporter):
    """Pin training totals above active and recent model/prediction pairs."""

    title = "Model training"
    overall_task = "models"
    phase_task = "preparation"
    initial_phase = "Preparing training"
    count_label = "published pairs"
    headers = ("Family", "Target", "Horizon", "Fold", "Status", "Model elapsed", "Operation")
    note = "Times update on progress events. Published pairs measure completed artifacts, not compute time."

    def _row(self, event: ProgressEvent, now: float | None) -> list[str]:
        family = (event.message or "").removeprefix("family=")
        return [family or "—", *super()._row(event, now)]
