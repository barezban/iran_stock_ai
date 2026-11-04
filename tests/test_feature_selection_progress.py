"""Progress plumbing preserves results and failure semantics."""
from contextvars import copy_context
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.feature_selection.progress import operation, reported_run, reported_schema, set_total
from src.feature_selection.unsupervised import UnsupervisedFeatureSelectionConfig, UnsupervisedFeatureSelectionPipeline
from src.feature_selection.feature_selector import SelectionFitContext
from src.utils.progress import ProgressStatus, NullProgressReporter


class Runner:
    def __init__(self, reporter, failure=None):
        self.progress = reporter
        self.failure = failure

    @reported_run
    def run(self):
        set_total(2)
        prepared = SimpleNamespace(fold=SimpleNamespace(horizon=5, fold_id=0))
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(copy_context().run, self.fit, prepared, target_name=name)
                       for name in ("a", "b")]
            return [f.result() for f in futures]

    @reported_schema("supervised")
    def fit(self, prepared, *, target_name):
        operation("mutual_information")
        if target_name == "b" and self.failure:
            raise self.failure
        operation("persisting supervised schema")
        return target_name


def test_parallel_counts_and_run_isolation():
    events = []
    runner = Runner(SimpleNamespace(report=events.append))
    assert runner.run() == Runner(NullProgressReporter()).run() == ["a", "b"]
    first = events[-1].run_id
    runner.run()
    assert events[-1].run_id != first
    for run_id in {e.run_id for e in events}:
        counts = [e.completed for e in events if e.run_id == run_id and e.task_id == "schemas"]
        assert counts == sorted(counts)
        assert counts[-1] == 2
    length = len(events)
    operation("outside run")
    assert len(events) == length


@pytest.mark.parametrize("error,status", [(RuntimeError("write failed"), ProgressStatus.FAILED),
                                         (KeyboardInterrupt(), ProgressStatus.CANCELLED)])
def test_failure_never_reports_overall_success(error, status):
    events = []
    with pytest.raises(type(error)):
        Runner(SimpleNamespace(report=events.append), error).run()
    assert events[-1].status is status
    assert events[-1].completed == 1
    assert not any(e.task_id == "schemas" and e.status is ProgressStatus.COMPLETED for e in events)


def test_block_progress_does_not_change_selection():
    events = []
    frame = pd.DataFrame({'a':np.arange(30.), 'b':np.arange(30.), 'c':np.ones(30),
                          'd':np.sin(np.arange(30.))})
    config = UnsupervisedFeatureSelectionConfig(statistics_block_size=2, verbose=False)
    context = SelectionFitContext(fold_id="window")

    class BlockRunner:
        progress = SimpleNamespace(report=events.append)

        @reported_run
        def run(self):
            return UnsupervisedFeatureSelectionPipeline(config).fit_blocks(
                tuple(frame.columns), lambda names:frame.loc[:,list(names)], fit_context=context).get_result()

    actual = BlockRunner().run()
    expected = UnsupervisedFeatureSelectionPipeline(config).fit_blocks(
        tuple(frame.columns), lambda names:frame.loc[:,list(names)], fit_context=context).get_result()
    assert actual.selected_features == expected.selected_features
    assert actual.selector_scores == expected.selector_scores
    assert actual.training_provenance == replace(
        expected.training_provenance, fitted_at_utc=actual.training_provenance.fitted_at_utc)
    blocks = [e for e in events if e.operation == "full-fold statistics and duplicates"]
    assert [e.completed for e in blocks] == [0,2,4]
    assert any(e.operation == 'unsupervised: correlation' for e in events)
