"""Dashboard regression coverage without fitting any models."""
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace

import pytest

from src.models.notebook_progress import TrainingNotebookProgressReporter
from src.utils.progress import ProgressEvent, ProgressStatus


def snapshot(task="models", **kwargs):
    return ProgressEvent("run", "model_training", task, ProgressStatus.STARTED, **kwargs)


def test_dashboard_pins_overall_and_keeps_active_models(monkeypatch):
    ipython = pytest.importorskip("IPython")
    display = pytest.importorskip("IPython.display")
    outputs = []
    handle = SimpleNamespace(update=lambda value, **kw: outputs.append(value))
    monkeypatch.setattr(ipython, "get_ipython", lambda: SimpleNamespace(kernel=True))
    monkeypatch.setattr(display, "display", lambda value, **kw: outputs.append(value) or handle)
    reporter = TrainingNotebookProgressReporter(max_tasks=1, min_interval_seconds=0)
    reporter.report(snapshot(completed=2, total=10, elapsed_seconds=120))
    active = snapshot("active", target="<target>", horizon=5, fold=0,
                      message="family=quantile", operation="fit <model>", elapsed_seconds=120)
    reporter.report(active)
    for number in range(3):
        item = replace(active, task_id=f"finished{number}", target=f"target{number}")
        reporter.report(item)
        reporter.report(replace(item, status=ProgressStatus.COMPLETED, elapsed_seconds=130))
    assert len(reporter._tasks) == 2  # active + one recent finished model
    assert len(reporter._starts) == 2
    content = outputs[-1]
    assert "2/10 published pairs (20.0%)" in content["text/plain"]
    assert "0/? operations" not in content["text/plain"]
    assert "&lt;target&gt;" in content["text/html"]
    assert "fit &lt;model&gt;" in content["text/html"]
    assert "0:00:10" in content["text/plain"]
    assert "target0" not in content["text/plain"]
    reporter.report(replace(snapshot(total=10, completed=2), status=ProgressStatus.FAILED))
    assert "failed" in outputs[-1]["text/plain"].splitlines()[0]
    assert "<progress" not in outputs[-1]["text/html"]
    reporter.report(replace(snapshot(total=3), run_id="new"))
    assert not reporter._tasks
    assert "target" not in outputs[-1]["text/plain"]


def test_plain_fallback_reports_context_and_terminal_failure(monkeypatch):
    ipython = pytest.importorskip("IPython")
    monkeypatch.setattr(ipython, "get_ipython", lambda: None)
    stream = StringIO()
    reporter = TrainingNotebookProgressReporter(stream=stream)
    reporter.report(snapshot(total=216, elapsed_seconds=3661))
    item = snapshot("model", target="Target_MaxReturn", horizon=5, fold=0,
                    operation="fitting", elapsed_seconds=3661)
    reporter.report(item)
    reporter.report(replace(item, status=ProgressStatus.CANCELLED, elapsed_seconds=3665))
    text = stream.getvalue()
    assert "0/216 published pairs" in text
    assert "1:01:01" in text
    assert "Target_MaxReturn | 5 | 0 | cancelled | 0:00:04" in text
    assert len(text.splitlines()) == 3
