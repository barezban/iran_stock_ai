"""Feature-selection dashboard behavior without expensive selector fits."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from io import StringIO
from threading import Barrier
from types import SimpleNamespace

import pytest

from src.feature_selection.notebook_progress import FeatureSelectionNotebookProgressReporter
from src.feature_selection.progress import operation, reported_run, reported_schema, set_total


class SelectionRun:
    def __init__(self, reporter, error=None):
        self.progress = reporter
        self.error = error
        self.barrier = Barrier(2)

    @reported_run
    def run(self):
        operation("reading target artifact")
        set_total(2)
        self.candidates(training_id="train-<window>")
        prepared = SimpleNamespace(fold=SimpleNamespace(horizon=5, fold_id=0))
        operation("preparing supervised training data: horizon=5, fold=0")
        if self.error:
            self.fit(prepared, target_name="a", parallel=False)
            self.fit(prepared, target_name="b", parallel=False)
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(copy_context().run, self.fit, prepared, target_name=name)
                           for name in ("a", "b")]
                return [future.result() for future in futures]

    @reported_schema("unsupervised")
    def candidates(self, *, training_id):
        operation("full-fold statistics and duplicates", total=20, unit="columns")
        operation("full-fold statistics and duplicates", completed=10, total=20,
                  unit="columns", update=True)
        operation("unsupervised: correlation")

    @reported_schema("supervised")
    def fit(self, prepared, *, target_name, parallel=True):
        operation("supervised: mutual_information")
        if parallel:
            self.barrier.wait(timeout=10)
        if target_name == "b" and self.error:
            raise self.error
        operation("persisting supervised schema")
        return target_name


@pytest.fixture
def display_output(monkeypatch):
    ipython = pytest.importorskip("IPython")
    display = pytest.importorskip("IPython.display")
    output = []
    handle = SimpleNamespace(update=lambda value, **kw: output.append(value))
    monkeypatch.setattr(ipython, "get_ipython", lambda: SimpleNamespace(kernel=True))
    monkeypatch.setattr(display, "display", lambda value, **kw: output.append(value) or handle)
    return output


def test_shared_windows_parallel_tasks_and_final_summary(display_output):
    reporter = FeatureSelectionNotebookProgressReporter(max_tasks=1, min_interval_seconds=0)
    runner = SelectionRun(reporter)
    assert runner.run() == ["a", "b"]
    texts = [content["text/plain"] for content in display_output]
    assert "0/? published supervised schemas" in texts[0]
    assert any("reading target artifact" in text for text in texts)
    assert any("0/2 published supervised schemas" in text and
               "Unsupervised | train-<window> | — | — | completed" in text for text in texts)
    assert any("(10/20 columns)" in text for text in texts)
    assert any("Supervised | a | 5 | 0 | started" in text and
               "Supervised | b | 5 | 0 | started" in text for text in texts)
    assert "Feature selection — completed | 2/2 published supervised schemas (100.0%)" in texts[-1]
    assert "Selection results finalized" in texts[-1]
    assert "0/? operations" not in texts[-1]
    assert len(reporter._tasks) == len(reporter._starts) == 1
    assert any("train-&lt;window&gt;" in content["text/html"] for content in display_output)
    first_run = reporter._run_id
    before = len(display_output)
    runner.run()
    assert reporter._run_id != first_run
    assert "0/? published supervised schemas" in display_output[before]["text/plain"]
    assert "train-<window>" not in display_output[before]["text/plain"]


@pytest.mark.parametrize("error,status", [(RuntimeError("write failed"), "failed"),
                                         (KeyboardInterrupt(), "cancelled")])
def test_failure_preserves_completed_count(display_output, error, status):
    reporter = FeatureSelectionNotebookProgressReporter(min_interval_seconds=0)
    with pytest.raises(type(error)) as caught:
        SelectionRun(reporter, error).run()
    assert caught.value is error
    content = display_output[-1]
    assert f"— {status} | 1/2 published supervised schemas" in content["text/plain"]
    assert f"Supervised | b | 5 | 0 | {status}" in content["text/plain"]
    assert "<progress" not in content["text/html"]
    assert "Selection results finalized" not in content["text/plain"]


def test_plain_fallback_keeps_stage_and_column_counts(monkeypatch):
    ipython = pytest.importorskip("IPython")
    monkeypatch.setattr(ipython, "get_ipython", lambda: None)
    stream = StringIO()
    SelectionRun(FeatureSelectionNotebookProgressReporter(
        stream=stream, min_interval_seconds=0)).run()
    text = stream.getvalue()
    assert "Unsupervised | train-<window>" in text
    assert "(10/20 columns)" in text
    assert "Supervised | a | 5 | 0" in text
    assert "completed | 2/2 published supervised schemas (100.0%)" in text
