"""Stock-oriented display preserves truthful coordinator counts."""
from types import SimpleNamespace

from src.features.progress import StockFeatureProgressReporter
from src.utils.progress import ProgressEvent, ProgressStatus


def test_stock_display_filters_generators_and_preserves_counts_and_errors():
    events = []
    reporter = StockFeatureProgressReporter(SimpleNamespace(report=events.append))
    def event(task, status=ProgressStatus.RUNNING, **kwargs):
        return ProgressEvent("run", "features", task, status, **kwargs)
    reporter.report(event("stock:A", completed=4, total=20, unit="generators"))
    assert not events
    generated = event("generation", completed=2, total=50, unit="stocks")
    reporter.report(generated)
    assert events[-1] == generated
    reporter.report(event("publication", completed=1, total=50, unit="artifacts"))
    assert events[-1].unit == "stocks"
    assert events[-1].completed == 1
    failure = event("stock:B", ProgressStatus.FAILED)
    reporter.report(failure)
    assert events[-1] == failure
