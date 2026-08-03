"""Tests for configuration-driven and observable preprocessing pipelines."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.core.stock_data import StockData
from src.loaders import CSVLoader
from src.preprocessing.adjustment import CorporateAction, CorporateActionConfig
from src.preprocessing.alignment import TradingCalendarConfig
from src.preprocessing.base import StockDataPreprocessor
from src.preprocessing.exceptions import (
    MissingValueError,
    PreprocessingExecutionError,
)
from src.preprocessing.preprocessing_pipeline import (
    CANONICAL_STAGE_ORDER,
    SAFE_DEFAULT_STAGES,
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    UniversePreprocessingPipeline,
    default_preprocessors,
)
from src.preprocessing.filtering import LiquidityFilterConfig


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE_COLUMN: ["2025-01-01", "2025-01-02"],
            JALALI_DATE_COLUMN: ["1403-10-12", "1403-10-13"],
            WEEKDAY_COLUMN: ["Wednesday", "Thursday"],
            VALUE: [1_000_000.0, 1_200_000.0],
            VOLUME: [10_000.0, 11_000.0],
            OPEN: [100.0, 105.0],
            HIGH: [110.0, 115.0],
            LOW: [95.0, 100.0],
            CLOSE: [105.0, 112.0],
            FINAL: [104.0, 111.0],
        }
    )


def _stock(tmp_path: Path, symbol: str = "FOLD", frame: pd.DataFrame | None = None) -> StockData:
    source = tmp_path / f"{symbol}.csv"
    (frame if frame is not None else _frame()).to_csv(
        source,
        index=False,
        encoding="utf-8-sig",
    )
    return CSVLoader().load(source)


class AddColumnStage(StockDataPreprocessor):
    def __init__(self) -> None:
        super().__init__(name="add_column")

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame["Added"] = 1.0
        return frame


class CrashingStage(StockDataPreprocessor):
    def __init__(self) -> None:
        super().__init__(name="crashing_stage")

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        raise RuntimeError("unexpected stage crash")


def test_safe_default_order_excludes_optional_unsafe_or_destructive_steps() -> None:
    config = PreprocessingPipelineConfig()

    assert config.enabled_stages == SAFE_DEFAULT_STAGES
    assert "price_normalizer" not in config.enabled_stages
    assert "liquidity_filter" not in config.enabled_stages
    assert "outlier_detector" not in config.enabled_stages


def test_enabled_stages_are_reordered_canonically_and_configured() -> None:
    action = CorporateAction(
        action_id="split",
        symbol="FOLD",
        action_type="split",
        announced_at="2025-01-01",
        effective_date="2025-01-02",
        price_factor=0.5,
        volume_factor=2.0,
    )
    config = PreprocessingPipelineConfig(
        enabled_stages=(
            "price_normalizer",
            "financial_data_validator",
            "corporate_action_adjuster",
            "data_cleaner",
            "liquidity_filter",
        ),
        corporate_actions=CorporateActionConfig(
            actions=(action,),
            as_of_date="2025-01-02",
        ),
        liquidity=LiquidityFilterConfig(min_average_volume=5_000),
    )

    stages = default_preprocessors(config)

    expected = tuple(name for name in CANONICAL_STAGE_ORDER if name in config.enabled_stages)
    assert tuple(stage.name for stage in stages) == expected
    assert stages[-2].name == "liquidity_filter"
    assert stages[-2].min_volume == 5_000  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled_stages": ("data_cleaner", "data_cleaner")},
        {"enabled_stages": ("unknown",)},
        {"cached_stages": ("price_normalizer",)},
        {
            "enabled_stages": ("data_cleaner",),
            "cached_stages": ("unknown",),
        },
        {"liquidity": "invalid"},
    ],
)
def test_pipeline_configuration_rejects_ambiguous_values(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        PreprocessingPipelineConfig(**kwargs)  # type: ignore[arg-type]


def test_success_report_records_columns_stages_source_and_rows(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    pipeline = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path),
        stages=[AddColumnStage()],
    )

    result = pipeline.fit_transform(stock)

    assert "Added" in result.data
    report = pipeline.last_report
    assert report is not None
    assert report.success
    assert report.symbol == "FOLD"
    assert report.source == (tmp_path / "FOLD.csv").resolve()
    assert report.rows_before == 2
    assert report.rows_after == 2
    assert report.columns_added == ("Added",)
    assert report.columns_removed == ()
    assert report.stage_names == ("add_column",)
    assert report.stages[0].success


def test_unexpected_failures_are_wrapped_and_reported(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    pipeline = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path),
        stages=[CrashingStage()],
    )

    with pytest.raises(PreprocessingExecutionError, match="unexpected stage crash") as captured:
        pipeline.fit_transform(stock)

    assert isinstance(captured.value.__cause__, RuntimeError)
    assert captured.value.operation == "fit_transform"
    report = pipeline.last_report
    assert report is not None
    assert not report.success
    assert report.error_type == "RuntimeError"
    assert report.stage_names == ("crashing_stage",)


def test_domain_errors_are_preserved_and_reported(tmp_path: Path) -> None:
    frame = _frame()
    frame.loc[0, VOLUME] = float("nan")
    stock = _stock(tmp_path, frame=frame)
    pipeline = PreprocessingPipeline(paths=Paths(project_root=tmp_path))

    with pytest.raises(MissingValueError):
        pipeline.fit_transform(stock)

    assert pipeline.last_report is not None
    assert not pipeline.last_report.success
    assert pipeline.last_report.error_type == "MissingValueError"


def test_configured_stage_cache_produces_observable_hit(tmp_path: Path) -> None:
    stock = _stock(tmp_path)
    config = PreprocessingPipelineConfig(
        enabled_stages=("data_cleaner",),
        cached_stages=("data_cleaner",),
    )
    pipeline = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path),
        config=config,
    )

    pipeline.fit_transform(stock)
    pipeline.transform(stock)

    assert pipeline.last_report is not None
    assert pipeline.last_report.stages[0].cached
    assert pipeline.last_report.stages[0].cache_status == "hit"


def test_universe_pipeline_aligns_and_reports_cross_symbol_stage(
    tmp_path: Path,
) -> None:
    first = _stock(tmp_path, "A")
    second = _stock(tmp_path, "B")
    pipeline = UniversePreprocessingPipeline(
        TradingCalendarConfig(sessions=("2025-01-01", "2025-01-02")),
        paths=Paths(project_root=tmp_path),
    )

    result = pipeline.fit_transform({"A": first, "B": second})

    assert tuple(result) == ("A", "B")
    assert all("IsObserved" in stock.data for stock in result.values())
    assert pipeline.last_report is not None
    assert pipeline.last_report.success
    assert pipeline.last_report.stage_names == ("trading_calendar_aligner",)
    assert pipeline.last_report.rows_before == 2
    assert pipeline.last_report.rows_after == 2
