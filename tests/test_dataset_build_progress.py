"""Dataset progress failure paths and reporter isolation."""
from types import SimpleNamespace

import pytest

from config.paths import Paths
from src.dataset_builder import SupervisedWalkForwardDatasetBuilder, ModelDatasetKey
from src.dataset_builder.progress import DatasetBuildProgress
from src.utils.progress import ProgressStatus


@pytest.mark.parametrize("error,expected", [(ValueError("bad input"),ProgressStatus.FAILED),
                                          (KeyboardInterrupt(),ProgressStatus.CANCELLED)])
def test_input_failure_and_cancellation_preserve_exception(tmp_path, monkeypatch, error, expected):
    events = []
    builder = SupervisedWalkForwardDatasetBuilder(Paths(project_root=tmp_path),
                progress=SimpleNamespace(report=events.append))
    def fail(*args):
        raise error
    monkeypatch.setattr(builder, '_read_schemas', fail)
    with pytest.raises(type(error)) as caught:
        builder.build_all(())
    assert caught.value is error
    assert events[-1].status is expected
    assert events[-1].completed == 0
    assert not any(e.status is ProgressStatus.COMPLETED for e in events)


def test_failed_publication_never_advances_count():
    events = []
    progress = DatasetBuildProgress(SimpleNamespace(report=events.append))
    progress.plan(2)
    progress.start_dataset(ModelDatasetKey('Target_MaxReturn',5,0))
    progress.published(reused=False)
    progress.start_dataset(ModelDatasetKey('Target_MaxReturn',5,1))
    progress.phase('publishing dataset artifact')
    progress.fail(OSError('disk full'))
    assert events[-1].completed == 1
    assert events[-1].status is ProgressStatus.FAILED
    assert events[-2].fold == 1


def test_callback_failure_does_not_mask_work(caplog):
    def broken(event):
        raise OSError('display closed')
    progress = DatasetBuildProgress(SimpleNamespace(report=broken))
    progress.plan(1)
    progress.start_dataset(ModelDatasetKey('Target_MaxReturn',5,0))
    progress.published(reused=True)
    progress.finalizing()
    progress.finish()
    assert progress.completed == progress.reused == 1
    assert len(caplog.records) == 1


def test_reject_invalid_reporter(tmp_path):
    with pytest.raises(TypeError, match='ProgressReporter'):
        SupervisedWalkForwardDatasetBuilder(Paths(project_root=tmp_path), progress=object())
