"""Evaluation progress is run-local and never changes computation semantics."""
from types import SimpleNamespace
import pytest

from src.evaluation.progress import reported_run, tracked, phase
from src.utils.progress import ProgressStatus


class Runner:
    def __init__(self, reporter):
        self.progress = reporter

    @reported_run
    def run(self, error=None):
        for value in tracked((1, 2, 3), "test units"):
            if error and value == 2:
                raise error
        phase("publication")
        return 6


def test_success_and_run_isolation():
    events = []
    runner = Runner(SimpleNamespace(report=events.append))
    assert runner.run() == 6
    assert events[-1].status == ProgressStatus.COMPLETED
    counts = [e.completed for e in events if e.task_id == "test units"]
    assert counts == sorted(counts) and counts[-1] == 3
    assert all(e.eta_seconds is None for e in events)
    before = len(events)
    phase("outside run")
    assert len(events) == before
    runner.run()
    assert events[0].run_id != events[-1].run_id


@pytest.mark.parametrize("error,status", [(ValueError("bad"), ProgressStatus.FAILED),
                                        (KeyboardInterrupt(), ProgressStatus.CANCELLED)])
def test_failure_preserves_exception_and_does_not_finish_counts(error, status):
    events = []
    with pytest.raises(type(error)) as caught:
        Runner(SimpleNamespace(report=events.append)).run(error)
    assert caught.value is error
    assert events[-1].status == status
    assert max(e.completed for e in events) == 1
    assert not any(e.status == ProgressStatus.COMPLETED for e in events)


def test_broken_reporter_does_not_interrupt_evaluation():
    def broken(event):
        raise OSError("display unavailable")
    assert Runner(SimpleNamespace(report=broken)).run() == 6
