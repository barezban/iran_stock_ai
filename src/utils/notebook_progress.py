"""Shared notebook dashboard for publication-based progress events."""
from __future__ import annotations

from html import escape
from typing import Any

from src.utils.progress import (
    NotebookProgressReporter, ProgressEvent, ProgressStatus, TERMINAL_STATUSES,
)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}"


class PublicationNotebookProgressReporter(NotebookProgressReporter):
    """Keep overall progress pinned above active and recent task rows.

    Times are snapshots at the latest event, not a background heartbeat. All
    active tasks remain visible; ``max_tasks`` limits retained terminal tasks.
    A new run resets the dashboard. Plain mode emits compact event lines.
    """

    title = "Publication"
    overall_task = "overall"
    phase_task = "preparation"
    initial_phase = "Preparing"
    count_label = "published artifacts"
    headers = ("Target", "Horizon", "Fold", "Status", "Elapsed", "Operation")
    note = "Times update on progress events. Counts measure completed artifacts, not compute time."

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._run_id: str | None = None
        self._overall: ProgressEvent | None = None
        self._phase = self.initial_phase
        self._tasks: dict[str, ProgressEvent] = {}
        self._starts: dict[str, float] = {}

    def _write(self, event: ProgressEvent) -> None:
        if event.run_id != self._run_id:
            self._run_id = event.run_id
            self._overall = None
            self._phase = self.initial_phase
            self._tasks.clear()
            self._starts.clear()
            self._handle = None
        self._record(event)
        content = self._content(event)
        if self._rich:
            try:
                from IPython import get_ipython
                from IPython.display import display

                if getattr(get_ipython(), "kernel", None) is not None:
                    if self._handle is None:
                        self._handle = display(content, raw=True, display_id=True)
                    else:
                        self._handle.update(content, raw=True)
                    if self._handle is not None:
                        return
            except Exception:
                pass
            self._rich = False
        if event.task_id == self.overall_task:
            line = content["text/plain"].splitlines()[0]
        elif event.task_id == self.phase_task:
            line = self._phase
        else:
            line = " | ".join(self._row(event, event.elapsed_seconds))
        print(line, file=self._stream, flush=True)

    def _record(self, event: ProgressEvent) -> None:
        """Store a task snapshot; subclasses may retain extra aggregate counters."""
        if event.task_id == self.overall_task:
            self._overall = event
        elif event.task_id == self.phase_task:
            self._phase = event.operation or event.status.value
        else:
            self._starts.setdefault(event.task_id, event.elapsed_seconds or 0.0)
            self._tasks.pop(event.task_id, None)
            self._tasks[event.task_id] = event
            finished = [key for key, value in self._tasks.items()
                        if value.status in TERMINAL_STATUSES]
            for key in finished[:-self._max_tasks]:
                del self._tasks[key]
                del self._starts[key]

    def _details(self) -> tuple[list[str], str]:
        """Return additional summary lines and their HTML representation."""
        return [], ""

    def _row(self, event: ProgressEvent, now: float | None) -> list[str]:
        elapsed = ((event.elapsed_seconds if event.status in TERMINAL_STATUSES else now) or 0.0)
        duration = max(0.0, elapsed - self._starts[event.task_id])
        operation = event.operation or "—"
        if event.total is not None:
            operation += f" ({event.completed}/{event.total} {event.unit})"
        return [event.target or event.task_id,
                str(event.horizon) if event.horizon is not None else "—",
                str(event.fold) if event.fold is not None else "—",
                event.status.value, _duration(duration), operation]

    def _content(self, latest: ProgressEvent) -> dict[str, str]:
        overall = self._overall
        status = overall.status.value if overall else "started"
        count = (f"{overall.completed}/{overall.total if overall.total is not None else '?'}"
                 if overall else "0/?")
        percent = (f" ({overall.fraction:.1%})" if overall and overall.fraction is not None
                   and overall.status not in {ProgressStatus.FAILED, ProgressStatus.CANCELLED} else "")
        heading = f"{self.title} — {status} | {count} {self.count_label}{percent} | elapsed {_duration(latest.elapsed_seconds)}"
        if overall and overall.message:
            heading += f" | {overall.message}"
        headers = self.headers
        # Active work first, then most recently finished work.
        tasks = list(reversed(self._tasks.values()))
        tasks.sort(key=lambda item: item.status in TERMINAL_STATUSES)
        rows = [self._row(item, latest.elapsed_seconds) for item in tasks]
        note = self.note
        details, details_html = self._details()
        plain = "\n".join([heading, *details, self._phase, " | ".join(headers),
                           *(" | ".join(row) for row in rows), note])
        table = "".join("<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>"
                        for row in rows)
        bar = ""
        if overall and overall.total and overall.status not in {ProgressStatus.FAILED, ProgressStatus.CANCELLED}:
            bar = f'<progress value="{overall.completed}" max="{overall.total}" style="width:100%"></progress>'
        html = (f'<div><strong>{escape(heading)}</strong>{bar}{details_html}<p>{escape(self._phase)}</p>'
                '<table><thead><tr>' + ''.join(f'<th>{escape(h)}</th>' for h in headers)
                + f'</tr></thead><tbody>{table}</tbody></table><small>{escape(note)}</small></div>')
        return {"text/plain": plain, "text/html": html}
