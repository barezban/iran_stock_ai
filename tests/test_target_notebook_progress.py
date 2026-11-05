"""Target dashboard counters and publication lifecycle without generating labels."""
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pytest

from src.targets.notebook_progress import TargetNotebookProgressReporter
from src.targets.progress import TargetProgress
from src.utils.progress import ProgressEvent, ProgressStatus


@pytest.fixture
def display_output(monkeypatch):
    ipython = pytest.importorskip("IPython")
    display = pytest.importorskip("IPython.display")
    output = []
    handle = SimpleNamespace(update=lambda value, **kw: output.append(value))
    monkeypatch.setattr(ipython, "get_ipython", lambda: SimpleNamespace(kernel=True))
    monkeypatch.setattr(display, "display", lambda value, **kw: output.append(value) or handle)
    return output


def test_generation_is_separate_from_publication(display_output):
    reporter = TargetNotebookProgressReporter(min_interval_seconds=0)
    progress = TargetProgress(reporter, (5, 10))
    progress.publication(ProgressStatus.STARTED)
    assert "awaiting input inventory" in display_output[-1]["text/plain"]
    progress.total = 4
    progress.generation(ProgressStatus.STARTED)
    progress.completed, progress.cache_hits = 4, 2
    progress.generation(ProgressStatus.COMPLETED)
    content = display_output[-1]
    assert "0/1 published market datasets" in content["text/plain"]
    assert "4/4 validated symbol/horizon sets (100.0%)" in content["text/plain"]
    assert "Cached stocks: 2" in content["text/plain"]
    assert "generation" not in reporter._tasks
    assert content["text/html"].count("<progress") == 2
    progress.emit("market", ProgressStatus.STARTED, operation="validating and publishing market target dataset")
    progress.published = 1
    progress.publication(ProgressStatus.COMPLETED)
    assert "completed | 1/1 published market datasets (100.0%)" in display_output[-1]["text/plain"]
    TargetProgress(reporter, (5, 10)).publication(ProgressStatus.STARTED)
    assert "awaiting input inventory" in display_output[-1]["text/plain"]
    assert "Cached stocks: 2" not in display_output[-1]["text/plain"]


def test_stock_context_local_counters_and_repeated_grading(display_output):
    reporter = TargetNotebookProgressReporter(max_tasks=1, min_interval_seconds=0)
    event = ProgressEvent("run", "target_generation", "stock:فولاد", ProgressStatus.STARTED,
                          symbol="فولاد", horizon=5, operation="calculating <return>", elapsed_seconds=10)
    reporter.report(event)
    assert "Stock targets | فولاد | 5" in display_output[-1]["text/plain"]
    assert "calculating &lt;return&gt;" in display_output[-1]["text/html"]
    reporter.report(replace(event, status=ProgressStatus.REUSED, elapsed_seconds=15))
    grading = replace(event, task_id="grading", symbol=None, operation="grading daily relevance groups",
                      completed=100, total=200, unit="date/horizon groups", elapsed_seconds=20)
    reporter.report(grading)
    assert "(100/200 date/horizon groups)" in display_output[-1]["text/plain"]
    assert "reused | 0:00:05" in display_output[-1]["text/plain"]
    reporter.report(replace(grading, completed=200, status=ProgressStatus.COMPLETED, elapsed_seconds=30))
    reporter.report(replace(grading, completed=0, elapsed_seconds=50))
    assert "started | 0:00:00" in display_output[-1]["text/plain"]
    assert len(reporter._tasks) == 1
    reporter.report(replace(grading, task_id="partitions", completed=1, total=3,
                            unit="partitions", operation="writing target partitions", elapsed_seconds=55))
    assert "Partition writing" in display_output[-1]["text/plain"]
    assert "(1/3 partitions)" in display_output[-1]["text/plain"]
    assert len(reporter._tasks) == 2  # all active operations stay visible


@pytest.mark.parametrize("status", [ProgressStatus.FAILED, ProgressStatus.CANCELLED])
def test_partial_or_failed_publication_never_looks_successful(display_output, status):
    reporter = TargetNotebookProgressReporter(min_interval_seconds=0)
    progress = TargetProgress(reporter, (5, 10))
    progress.total, progress.completed = 4, 2
    progress.generation(status)
    progress.published = 1  # partial-universe publication is possible
    progress.publication(status)
    content = display_output[-1]
    assert f"{status.value} | 1/1 published market datasets" in content["text/plain"]
    assert "2/4 validated symbol/horizon sets" in content["text/plain"]
    assert "100%" not in content["text/plain"]
    assert "<progress" not in content["text/html"]


def test_plain_fallback_handles_generation_without_task_timer(monkeypatch):
    ipython = pytest.importorskip("IPython")
    monkeypatch.setattr(ipython, "get_ipython", lambda: None)
    stream = StringIO()
    progress = TargetProgress(TargetNotebookProgressReporter(stream=stream, min_interval_seconds=0), (5,))
    progress.publication(ProgressStatus.STARTED)
    progress.total, progress.completed, progress.cache_hits = 1, 1, 1
    progress.generation(ProgressStatus.COMPLETED)
    progress.published = 1
    progress.publication(ProgressStatus.COMPLETED)
    text = stream.getvalue()
    assert "1/1 validated symbol/horizon sets (100.0%) | Cached stocks: 1" in text
    assert "completed | 1/1 published market datasets" in text
    assert len(text.splitlines()) == 3
