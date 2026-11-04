"""Per-execution dataset progress, separate from dataset configuration/identity."""
from __future__ import annotations

import logging
from time import monotonic
from uuid import uuid4

from src.utils.progress import ProgressEvent, ProgressReporter, ProgressStatus
from .model_contracts import ModelDatasetKey


class DatasetBuildProgress:
    """Sequential build reporting; completion means publication has succeeded."""

    def __init__(self, reporter: ProgressReporter) -> None:
        self.reporter = reporter
        self.run_id = uuid4().hex
        self.started = monotonic()
        self.total: int | None = None
        self.completed = 0
        self.reused = 0
        self.key: ModelDatasetKey | None = None
        self._warned = False

    def _emit(self, task: str, status: ProgressStatus, **kwargs: object) -> None:
        event = ProgressEvent(
            self.run_id, "dataset_building", task, status,
            elapsed_seconds=monotonic()-self.started, **kwargs,
        )
        try:
            self.reporter.report(event)
        except Exception:
            if not self._warned:
                self._warned = True
                try:
                    logging.getLogger(__name__).warning("Dataset progress callback failed", exc_info=True)
                except Exception:
                    pass

    def overall(self, status: ProgressStatus = ProgressStatus.RUNNING) -> None:
        self._emit("datasets", status, completed=self.completed, total=self.total,
                   unit="datasets", message=f"Verified reused artifacts: {self.reused}")

    def plan(self, total: int) -> None:
        self.total = total
        self.overall(ProgressStatus.STARTED)

    def phase(self, operation: str) -> None:
        # Phase transitions bypass throttling: an opaque read/fit may take hours.
        self._detail(ProgressStatus.STARTED, operation=operation)

    def _detail(self, status: ProgressStatus, **kwargs: object) -> None:
        if self.key is None:
            self._emit("inputs", status, parent_task_id="datasets", **kwargs)
        else:
            key = self.key
            self._emit(f"dataset:{key.target_name}:{key.horizon}:{key.fold_id}", status,
                       parent_task_id="datasets", target=key.target_name,
                       horizon=key.horizon, fold=key.fold_id, **kwargs)

    def start_dataset(self, key: ModelDatasetKey) -> None:
        if self.key is None:
            self._detail(ProgressStatus.COMPLETED, operation="inputs ready")
        self.key = key
        self.phase("validating selection training provenance")

    def published(self, *, reused: bool) -> None:
        self._detail(ProgressStatus.REUSED if reused else ProgressStatus.COMPLETED,
                     operation="dataset published and verified")
        self.completed += 1
        self.reused += int(reused)
        self.overall()

    def finish(self) -> None:
        self._detail(ProgressStatus.COMPLETED, operation="build references finalized")
        self.overall(ProgressStatus.COMPLETED)

    def finalizing(self) -> None:
        self.key = None
        self.phase("finalizing build references")

    def fail(self, error: BaseException) -> None:
        status = ProgressStatus.CANCELLED if isinstance(error, KeyboardInterrupt) else ProgressStatus.FAILED
        self._detail(status, operation=f"build stopped: {type(error).__name__}")
        self.overall(status)
