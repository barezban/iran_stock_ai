"""Shared progress reporting without running expensive processing stages."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from io import StringIO
from types import SimpleNamespace

import pytest

from src.utils.progress import (
    LoggingProgressReporter, NotebookProgressReporter, NullProgressReporter,
    ProgressEvent, ProgressReporter, ProgressStatus, format_progress,
)


def event(**kwargs):
    return replace(ProgressEvent("run", "features", "universe", ProgressStatus.RUNNING,
                                 completed=2, total=10), **kwargs)


@pytest.mark.parametrize("changes", [
    {"run_id": ""}, {"stage": "a\nb"}, {"task_id": " "}, {"status": "running"},
    {"completed": True}, {"completed": -1}, {"total": 1}, {"total": 1.5},
    {"horizon": 0}, {"fold": -1}, {"elapsed_seconds": float("nan")},
    {"eta_seconds": -1}, {"elapsed_seconds": True}, {"symbol": "a\nb"},
    {"parent_task_id": "universe"}, {"status": ProgressStatus.COMPLETED},
    {"status": ProgressStatus.REUSED},
    {"status": ProgressStatus.FAILED, "eta_seconds": 3},
])
def test_invalid_contract(changes):
    with pytest.raises((ValueError, TypeError)):
        event(**changes)


def test_immutable_and_indeterminate():
    e = event()
    assert e.fraction == .2
    with pytest.raises(FrozenInstanceError):
        e.completed = 3
    assert event(total=None).fraction is None
    assert event(completed=0, total=0).fraction is None
    assert "ETA" not in format_progress(e)
    assert "2/?" in format_progress(event(total=None))
    assert "100%" not in format_progress(event(completed=10, status=ProgressStatus.FAILED))


def test_null_and_protocol():
    reporter = NullProgressReporter()
    assert isinstance(reporter, ProgressReporter)
    assert reporter.report(event()) is None


def test_throttle_and_lifecycle_bypass():
    clock = [0.]
    output = StringIO()
    reporter = NotebookProgressReporter(rich=False, stream=output, clock=lambda: clock[0])
    reporter.report(event(status=ProgressStatus.STARTED, completed=0))
    reporter.report(event())  # throttled
    clock[0] = 1
    reporter.report(event())
    reporter.report(event(completed=10, status=ProgressStatus.COMPLETED))
    assert len(output.getvalue().splitlines()) == 3
    assert "100%" in output.getvalue()
    assert not reporter._last


@pytest.mark.parametrize("status", [ProgressStatus.REUSED, ProgressStatus.FAILED, ProgressStatus.CANCELLED])
def test_terminal_not_hidden(status):
    output = StringIO()
    reporter = NotebookProgressReporter(rich=False, stream=output, clock=lambda: 0)
    reporter.report(event())
    reporter.report(event(completed=10, status=status))
    assert status.value in output.getvalue()
    assert not reporter._last


def test_task_and_run_isolation_and_bounded_display():
    reporter = NotebookProgressReporter(rich=False, stream=StringIO(), max_tasks=2, clock=lambda: 0)
    for i in range(4):
        reporter.report(event(run_id=str(i)))
    assert len(reporter._lines) == 2
    assert len(reporter._last) == 4


def test_threaded_events_are_not_lost():
    output = StringIO()
    reporter = NotebookProgressReporter(rich=False, stream=output)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: reporter.report(event(task_id=str(i), completed=10,
                      status=ProgressStatus.COMPLETED)), range(100)))
    assert len(output.getvalue().splitlines()) == 100
    assert not reporter._last


def test_logging_structured_event(caplog):
    reporter = LoggingProgressReporter(min_interval_seconds=0)
    e = event(status=ProgressStatus.FAILED, message="Could not publish")
    reporter.report(e)
    assert caplog.records[-1].progress_event is e
    assert caplog.records[-1].levelname == "ERROR"


def test_broken_output_does_not_break_computation(caplog):
    class BrokenStream:
        def write(self, text):
            raise OSError("closed")

    reporter = NotebookProgressReporter(rich=False, stream=BrokenStream(), min_interval_seconds=0)
    reporter.report(event())
    reporter.report(event(completed=10, status=ProgressStatus.COMPLETED))
    assert len(caplog.records) == 1
    assert not reporter._last


def test_notebook_display_update(monkeypatch):
    ipython = pytest.importorskip("IPython")
    display_module = pytest.importorskip("IPython.display")
    calls = []
    handle = SimpleNamespace(update=lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(ipython, "get_ipython", lambda: SimpleNamespace(kernel=True))
    monkeypatch.setattr(display_module, "display", lambda *a, **k: calls.append((a,k)) or handle)
    stream = StringIO()
    reporter = NotebookProgressReporter(stream=stream, min_interval_seconds=0)
    reporter.report(event())
    reporter.report(event(completed=10, status=ProgressStatus.COMPLETED))
    assert len(calls) == 2
    assert calls[0][1]["display_id"] is True
    assert "100%" in calls[1][0][0]["text/plain"]
    assert not stream.getvalue()


def test_notebook_failure_falls_back(monkeypatch):
    ipython = pytest.importorskip("IPython")
    monkeypatch.setattr(ipython, "get_ipython", lambda: None)
    output = StringIO()
    NotebookProgressReporter(stream=output).report(event())
    assert "20%" in output.getvalue()


@pytest.mark.parametrize("interval", [-1, True, float("nan"), float("inf")])
def test_invalid_interval(interval):
    with pytest.raises(ValueError):
        NotebookProgressReporter(min_interval_seconds=interval)
