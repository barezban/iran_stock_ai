"""Exercise the dataset dashboard with real builder progress events."""
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pytest

from src.dataset_builder import ModelDatasetKey
from src.dataset_builder.notebook_progress import DatasetNotebookProgressReporter
from src.dataset_builder.progress import DatasetBuildProgress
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


def test_builder_lifecycle_and_reuse(display_output):
    reporter = DatasetNotebookProgressReporter(max_tasks=1, min_interval_seconds=0)
    progress = DatasetBuildProgress(reporter)
    progress.overall(ProgressStatus.STARTED)
    progress.phase("reading supervised selection schemas")
    assert "0/? verified datasets" in display_output[-1]["text/plain"]
    assert "reading supervised selection schemas" in display_output[-1]["text/plain"]
    progress.plan(2)
    progress.start_dataset(ModelDatasetKey("Target_MaxReturn", 5, 0))
    progress.phase("reading selected features for train/validation/test")
    progress.published(reused=True)
    assert "reused" in display_output[-1]["text/plain"]
    assert "Verified reused artifacts: 1" in display_output[-1]["text/plain"]
    progress.start_dataset(ModelDatasetKey("Target_MaxReturn", 5, 1))
    assert len(reporter._tasks) == 2  # one active plus one recent finished
    progress.published(reused=False)
    assert len(reporter._tasks) == 1
    progress.finalizing()
    assert "finalizing build references" in display_output[-1]["text/plain"]
    assert "Walk-forward datasets — running" in display_output[-1]["text/plain"]
    progress.finish()
    text = display_output[-1]["text/plain"]
    assert "Walk-forward datasets — completed | 2/2 verified datasets (100.0%)" in text
    assert "build references finalized" in text
    assert "Verified reused artifacts: 1" in text
    assert "0/? tasks" not in text
    assert "Family" not in text
    assert "Dataset elapsed" in text
    # Reusing the reporter starts a separate display and clears old rows/counts.
    DatasetBuildProgress(reporter).overall(ProgressStatus.STARTED)
    assert not reporter._tasks
    assert "Verified reused artifacts: 0" in display_output[-1]["text/plain"]


@pytest.mark.parametrize("error,status", [(OSError("disk full"), "failed"),
                                         (KeyboardInterrupt(), "cancelled")])
def test_failed_publication_and_cancellation(display_output, error, status):
    reporter = DatasetNotebookProgressReporter(min_interval_seconds=0)
    progress = DatasetBuildProgress(reporter)
    progress.plan(2)
    progress.start_dataset(ModelDatasetKey("Target_MaxReturn", 5, 0))
    progress.published(reused=False)
    progress.start_dataset(ModelDatasetKey("Target_MaxReturn", 5, 1))
    progress.phase("publishing dataset artifact")
    progress.fail(error)
    content = display_output[-1]
    assert f"— {status} | 1/2 verified datasets" in content["text/plain"]
    assert f"build stopped: {type(error).__name__}" in content["text/plain"]
    assert "<progress" not in content["text/html"]


def test_percentage_durations_and_html_escaping(display_output):
    reporter = DatasetNotebookProgressReporter(min_interval_seconds=0)
    overall = ProgressEvent("run", "dataset_building", "datasets", ProgressStatus.RUNNING,
                            completed=215, total=216, elapsed_seconds=10668)
    reporter.report(overall)
    assert "99.5%" in display_output[-1]["text/plain"]
    assert "2:57:48" in display_output[-1]["text/plain"]
    item = ProgressEvent("run", "dataset_building", "dataset:example", ProgressStatus.STARTED,
                         target="<target>", horizon=10, fold=0, operation="read <features>",
                         elapsed_seconds=10668)
    reporter.report(item)
    reporter.report(replace(item, status=ProgressStatus.REUSED, elapsed_seconds=10673))
    reporter.report(replace(overall, elapsed_seconds=10698))
    content = display_output[-1]
    assert "reused | 0:00:05" in content["text/plain"]  # finished duration is frozen
    assert "&lt;target&gt;" in content["text/html"]
    assert "read &lt;features&gt;" in content["text/html"]


def test_display_failure_falls_back_to_compact_text(monkeypatch):
    ipython = pytest.importorskip("IPython")
    display = pytest.importorskip("IPython.display")
    monkeypatch.setattr(ipython, "get_ipython", lambda: SimpleNamespace(kernel=True))
    def broken(*args, **kwargs):
        raise OSError("display closed")
    monkeypatch.setattr(display, "display", broken)
    stream = StringIO()
    progress = DatasetBuildProgress(DatasetNotebookProgressReporter(stream=stream))
    progress.plan(1)
    progress.start_dataset(ModelDatasetKey("Target_MaxReturn", 5, 0))
    progress.published(reused=True)
    progress.finalizing()
    progress.finish()
    text = stream.getvalue()
    assert "Target_MaxReturn | 5 | 0 | reused" in text
    assert "1/1 verified datasets (100.0%)" in text
    assert "Verified reused artifacts: 1" in text
