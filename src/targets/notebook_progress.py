"""Notebook progress for target computation and market dataset publication."""
from __future__ import annotations

from html import escape

from src.utils.notebook_progress import PublicationNotebookProgressReporter
from src.utils.progress import ProgressEvent, ProgressStatus, TERMINAL_STATUSES


class TargetNotebookProgressReporter(PublicationNotebookProgressReporter):
    """Keep validated target sets separate from successful market publication.

    Generation includes validated cache hits. All active operations remain
    visible with ``max_tasks`` recent terminal rows. Counters use their original
    units: stocks, symbol/horizon sets, ranking groups, and partitions.
    """

    title = "Target generation"
    overall_task = "publication"
    phase_task = "market"
    initial_phase = "Preparing target generation"
    count_label = "published market datasets"
    headers = ("Task", "Symbol", "Horizon", "Status", "Task elapsed", "Operation")
    note = ("Times update on progress events. Generation can finish before grading and publication. "
            "Counts measure validated work, not compute time; partial-universe publication can still fail overall.")

    def _record(self, event: ProgressEvent) -> None:
        # The first event of a new run has already reset the shared dashboard.
        if getattr(self, "_generation_run", None) != event.run_id:
            self._generation_run = event.run_id
            self._generation: ProgressEvent | None = None
        if event.task_id == "generation":
            self._generation = event
            return
        # Validation may grade the universe again. Start a fresh timer for
        # that pass rather than including the preceding completed pass.
        previous = self._tasks.get(event.task_id)
        if (previous and previous.status in TERMINAL_STATUSES
                and event.status is ProgressStatus.STARTED):
            self._starts.pop(event.task_id, None)
        super()._record(event)

    def _row(self, event: ProgressEvent, now: float | None) -> list[str]:
        if event.task_id == "generation":
            return self._details()[0]
        row = super()._row(event, now)
        task = {"reading": "Input loading", "grading": "Relevance grading",
                "partitions": "Partition writing"}.get(event.task_id, "Stock targets")
        return [task, event.symbol or "—", row[1], *row[3:]]

    def _details(self) -> tuple[list[str], str]:
        generation = self._generation
        if generation is None:
            text = "Validated symbol/horizon sets: awaiting input inventory"
            return [text], f"<p>{escape(text)}</p>"
        count = f"{generation.completed}/{generation.total if generation.total is not None else '?'}"
        failed = generation.status in {ProgressStatus.FAILED, ProgressStatus.CANCELLED}
        percent = f" ({generation.fraction:.1%})" if generation.fraction is not None and not failed else ""
        text = f"Generation — {generation.status.value} | {count} validated symbol/horizon sets{percent}"
        if generation.message:
            text += f" | {generation.message}"
        bar = (f'<progress value="{generation.completed}" max="{generation.total}" style="width:100%"></progress>'
               if generation.total and not failed else "")
        return [text], f"<p>{escape(text)}</p>{bar}"
