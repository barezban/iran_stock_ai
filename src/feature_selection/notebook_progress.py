"""Notebook dashboard for two-stage feature selection."""
from __future__ import annotations

from src.utils.notebook_progress import PublicationNotebookProgressReporter
from src.utils.progress import ProgressEvent, ProgressStatus


class FeatureSelectionNotebookProgressReporter(PublicationNotebookProgressReporter):
    """Show shared candidate windows and parallel supervised selection tasks.

    The overall count comes exclusively from published supervised schemas.
    All active tasks remain visible; ``max_tasks`` bounds recent terminal rows.
    Column counters remain local to their operation, separate from publication.
    """

    title = "Feature selection"
    overall_task = "schemas"
    phase_task = "inputs"
    initial_phase = "Preparing feature selection"
    count_label = "published supervised schemas"
    headers = ("Stage", "Target / training window", "Horizon", "Fold", "Status",
               "Task elapsed", "Operation")
    note = ("Times update on progress events. Overall progress counts published supervised schemas, "
            "not compute time. Unsupervised windows are shared; column counts describe only the current operation.")

    def _row(self, event: ProgressEvent, now: float | None) -> list[str]:
        row = super()._row(event, now)
        if event.task_id.startswith("unsupervised:"):
            row[0] = event.task_id.removeprefix("unsupervised:")
            return ["Unsupervised", *row]
        return ["Supervised", *row]

    def _content(self, latest: ProgressEvent) -> dict[str, str]:
        # Input events also describe per-fold preparation, so replace stale
        # preparation text when a selection task starts doing the actual work.
        if latest.task_id.startswith("unsupervised:"):
            self._phase = "Selecting candidates for a shared training window"
        elif latest.task_id.startswith("supervised:"):
            self._phase = "Selecting features for target / horizon / fold schemas"
        if self._overall and self._overall.status is ProgressStatus.COMPLETED:
            self._phase = "Selection results finalized"
        return super()._content(latest)
