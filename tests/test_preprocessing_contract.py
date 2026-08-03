"""Contract tests for core-integrated preprocessing stages."""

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
from src.core.stage import PipelineStage
from src.core.stock_data import StockData
from src.loaders import CSVLoader
from src.preprocessing.adjustment import CorporateActionAdjuster
from src.preprocessing.alignment import TradingCalendarAligner, TradingCalendarConfig
from src.preprocessing.base import BasePreprocessor, StockDataPreprocessor
from src.preprocessing.cleaning import DataCleaner
from src.preprocessing.duplicate_handler import DuplicateHandler
from src.preprocessing.filtering import LiquidityFilter
from src.preprocessing.missing_values import MissingValueHandler
from src.preprocessing.normalization import PriceNormalizer
from src.preprocessing.outliers import OutlierDetector
from src.preprocessing.preprocessing_pipeline import (
    SAFE_DEFAULT_STAGES,
    PreprocessingPipeline,
    default_preprocessors,
)
from src.preprocessing.resampling import OHLCVResampler
from src.preprocessing.validation import FinancialDataValidator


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


def _loaded_stock(tmp_path: Path) -> StockData:
    source = tmp_path / "FOLD.csv"
    _frame().to_csv(source, index=False, encoding="utf-8-sig")
    return CSVLoader().load(source)


class CloseCopyPreprocessor(StockDataPreprocessor):
    def __init__(self) -> None:
        super().__init__(name="close_copy")

    def transform_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        frame["CloseCopy"] = frame[CLOSE]
        return frame


@pytest.mark.parametrize(
    "stage",
    [
        CorporateActionAdjuster(),
        DataCleaner(),
        DuplicateHandler(),
        FinancialDataValidator(),
        LiquidityFilter(),
        MissingValueHandler(),
        OutlierDetector(),
        PriceNormalizer(),
    ],
)
def test_stock_preprocessors_share_the_core_stage_contract(
    stage: StockDataPreprocessor,
) -> None:
    assert isinstance(stage, BasePreprocessor)
    assert isinstance(stage, PipelineStage)
    assert stage.name


def test_non_stock_preprocessors_also_use_the_core_stage_contract() -> None:
    assert isinstance(
        TradingCalendarAligner(
            TradingCalendarConfig(sessions=("2025-01-01",))
        ),
        PipelineStage,
    )
    assert isinstance(OHLCVResampler(), PipelineStage)


def test_stock_adapter_preserves_identity_provenance_and_input_frame(
    tmp_path: Path,
) -> None:
    stock = _loaded_stock(tmp_path)
    original = stock.data.copy(deep=True)

    result = CloseCopyPreprocessor().fit_transform(stock)

    assert result is not stock
    assert result.symbol == stock.symbol
    assert result.provenance is stock.provenance
    assert result.enforce_price_bounds == stock.enforce_price_bounds
    assert result.enforce_positive_prices == stock.enforce_positive_prices
    assert "CloseCopy" in result.data
    pd.testing.assert_frame_equal(stock.data, original)


def test_stock_adapter_rejects_bare_dataframes() -> None:
    with pytest.raises(TypeError, match="requires StockData"):
        CloseCopyPreprocessor().transform(_frame())  # type: ignore[arg-type]


def test_preprocessing_pipeline_uses_core_lifecycle_and_metadata(tmp_path: Path) -> None:
    stock = _loaded_stock(tmp_path)
    stage = CloseCopyPreprocessor()
    pipeline = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path),
        stages=[stage],
    )

    result = pipeline.fit_transform(stock)

    assert isinstance(result, StockData)
    assert "CloseCopy" in result.data
    assert stage.is_fitted
    assert pipeline.is_fitted
    assert pipeline.last_run is not None
    assert pipeline.last_run.success
    assert pipeline.last_run.stages[0].stage_name == "close_copy"


def test_default_preprocessing_pipeline_accepts_loader_stock_data(
    tmp_path: Path,
) -> None:
    stock = _loaded_stock(tmp_path)
    pipeline = PreprocessingPipeline(paths=Paths(project_root=tmp_path))

    result = pipeline.fit_transform(stock)

    assert isinstance(result, StockData)
    assert result.symbol == stock.symbol
    assert result.provenance is stock.provenance
    assert "LogClose" not in result.data
    assert tuple(stage.name for stage in pipeline.stages) == SAFE_DEFAULT_STAGES
    assert len(pipeline.stages) == len(default_preprocessors())


def test_preprocessing_pipeline_rejects_incompatible_input_and_stage(
    tmp_path: Path,
) -> None:
    pipeline = PreprocessingPipeline(
        paths=Paths(project_root=tmp_path),
        use_default_stages=False,
    )
    with pytest.raises(TypeError, match="requires StockData"):
        pipeline.fit_transform(_frame())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must inherit"):
        pipeline.add_preprocessor(OHLCVResampler())  # type: ignore[arg-type]


def test_default_stages_are_fresh_core_compatible_instances() -> None:
    first = default_preprocessors()
    second = default_preprocessors()

    assert all(isinstance(stage, StockDataPreprocessor) for stage in first)
    assert [stage.name for stage in first] == [stage.name for stage in second]
    assert all(left is not right for left, right in zip(first, second))


def test_calendar_aligner_returns_an_independent_dictionary(tmp_path: Path) -> None:
    stock = _loaded_stock(tmp_path)
    source = {stock.symbol: stock}

    result = TradingCalendarAligner(
        TradingCalendarConfig(sessions=("2025-01-01", "2025-01-02"))
    ).fit_transform(source)

    assert tuple(result) == (stock.symbol,)
    assert result is not source
    assert result[stock.symbol] is not stock
    assert result[stock.symbol].provenance is stock.provenance
    assert result[stock.symbol].data["IsObserved"].all()
