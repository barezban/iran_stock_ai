"""Notebook dashboard for walk-forward dataset publication."""
from src.utils.notebook_progress import PublicationNotebookProgressReporter
from src.utils.progress import ProgressEvent


class DatasetNotebookProgressReporter(PublicationNotebookProgressReporter):
    """Show verified dataset totals, reuse, and active/recent dataset operations.

    ``max_tasks`` bounds recent finished rows; active rows remain visible.
    Times refresh on events. The reporter performs no dataset reads or writes.
    """

    title = "Walk-forward datasets"
    overall_task = "datasets"
    phase_task = "inputs"
    initial_phase = "Preparing dataset build"
    count_label = "verified datasets"
    headers = ("Target", "Horizon", "Fold", "Status", "Dataset elapsed", "Operation")
    note = ("Times update on progress events. Verified datasets include reused artifacts. "
            "Percentages measure dataset counts, not compute time.")

    def _write(self, event: ProgressEvent) -> None:
        if event.task_id.startswith("dataset:") and event.run_id == self._run_id:
            self._phase = "Building target / horizon / fold datasets"
        super()._write(event)
