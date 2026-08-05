"""Configuration-driven preprocessing pipelines with structured reports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

from config.paths import DEFAULT_PATHS, Paths
from src.core.exceptions import IranStockAIException
from src.core.metadata import StageMetadata
from src.core.pipeline import Pipeline
from src.core.stage import PipelineStage
from src.core.stock_data import StockData
from src.core.types import StockDictionary

from .adjustment import CorporateActionAdjuster, CorporateActionConfig
from .alignment import TradingCalendarAligner, TradingCalendarConfig
from .base import StockDataPreprocessor
from .cleaning import DataCleaner, DataCleaningConfig
from .duplicate_handler import DuplicateHandler
from .exceptions import (
    MissingValueConfigurationError,
    PreprocessingExecutionError,
)
from .filtering import LiquidityFilter, LiquidityFilterConfig
from .missing_values import MissingValueConfig, MissingValueHandler
from .normalization import PriceNormalizationConfig, PriceNormalizer
from .outliers import OutlierDetectionConfig, OutlierDetector
from .validation import FinancialDataValidator, FinancialValidationConfig


StageName = Literal[
    "data_cleaner",
    "duplicate_handler",
    "corporate_action_adjuster",
    "missing_value_handler",
    "financial_data_validator",
    "outlier_detector",
    "liquidity_filter",
    "price_normalizer",
]
CANONICAL_STAGE_ORDER: tuple[StageName, ...] = (
    "data_cleaner",
    "duplicate_handler",
    "corporate_action_adjuster",
    "missing_value_handler",
    "financial_data_validator",
    "outlier_detector",
    "liquidity_filter",
    "price_normalizer",
)
SAFE_DEFAULT_STAGES: tuple[StageName, ...] = (
    "data_cleaner",
    "duplicate_handler",
    "missing_value_handler",
    "financial_data_validator",
)
Operation = Literal["fit", "transform", "fit_transform"]


@dataclass(frozen=True, slots=True)
class PreprocessingPipelineConfig:
    """Enabled stock stages, their policies, and cache selection."""

    enabled_stages: tuple[StageName, ...] = SAFE_DEFAULT_STAGES
    cached_stages: tuple[StageName, ...] = ()
    data_cleaning: DataCleaningConfig = field(default_factory=DataCleaningConfig)
    corporate_actions: CorporateActionConfig = field(
        default_factory=CorporateActionConfig
    )
    missing_values: MissingValueConfig = field(default_factory=MissingValueConfig)
    financial_validation: FinancialValidationConfig = field(
        default_factory=FinancialValidationConfig
    )
    outlier_detection: OutlierDetectionConfig = field(
        default_factory=OutlierDetectionConfig
    )
    liquidity: LiquidityFilterConfig = field(default_factory=LiquidityFilterConfig)
    price_normalization: PriceNormalizationConfig = field(
        default_factory=PriceNormalizationConfig
    )

    def __post_init__(self) -> None:
        configured_types = (
            ("data_cleaning", self.data_cleaning, DataCleaningConfig),
            ("outlier_detection", self.outlier_detection, OutlierDetectionConfig),
            ("liquidity", self.liquidity, LiquidityFilterConfig),
            ("price_normalization", self.price_normalization, PriceNormalizationConfig),
        )
        for name, value, expected_type in configured_types:
            if not isinstance(value, expected_type):
                raise TypeError(f"{name} must be {expected_type.__name__}.")
        enabled = tuple(self.enabled_stages)
        cached = tuple(self.cached_stages)
        known = set(CANONICAL_STAGE_ORDER)
        if len(set(enabled)) != len(enabled):
            raise ValueError("enabled_stages cannot contain duplicates.")
        if len(set(cached)) != len(cached):
            raise ValueError("cached_stages cannot contain duplicates.")
        unknown_enabled = sorted(set(enabled).difference(known))
        unknown_cached = sorted(set(cached).difference(known))
        if unknown_enabled or unknown_cached:
            raise ValueError(
                f"Unknown preprocessing stages: {unknown_enabled + unknown_cached}."
            )
        if not set(cached).issubset(enabled):
            raise ValueError("cached_stages must also be enabled.")
        ordered_enabled = tuple(stage for stage in CANONICAL_STAGE_ORDER if stage in enabled)
        ordered_cached = tuple(stage for stage in CANONICAL_STAGE_ORDER if stage in cached)
        object.__setattr__(self, "enabled_stages", ordered_enabled)
        object.__setattr__(self, "cached_stages", ordered_cached)


@dataclass(frozen=True, slots=True)
class PreprocessingRunReport:
    """Stable summary of one stock or universe preprocessing invocation."""

    pipeline_name: str
    run_id: str
    operation: str
    success: bool
    symbol: str | None
    source: Path | None
    rows_before: int | None
    rows_after: int | None
    columns_added: tuple[str, ...]
    columns_removed: tuple[str, ...]
    stage_names: tuple[str, ...]
    stages: tuple[StageMetadata, ...]
    duration_seconds: float
    error_type: str
    message: str


def default_preprocessors(
    config: PreprocessingPipelineConfig | None = None,
) -> tuple[StockDataPreprocessor, ...]:
    """Build fresh stages in the canonical safe order."""
    selected_config = config or PreprocessingPipelineConfig()
    factories: dict[StageName, StockDataPreprocessor] = {
        "data_cleaner": DataCleaner(selected_config.data_cleaning),
        "duplicate_handler": DuplicateHandler(),
        "corporate_action_adjuster": CorporateActionAdjuster(
            selected_config.corporate_actions
        ),
        "missing_value_handler": MissingValueHandler(selected_config.missing_values),
        "financial_data_validator": FinancialDataValidator(
            selected_config.financial_validation
        ),
        "outlier_detector": OutlierDetector(selected_config.outlier_detection),
        "liquidity_filter": LiquidityFilter(config=selected_config.liquidity),
        "price_normalizer": PriceNormalizer(selected_config.price_normalization),
    }
    stages = tuple(factories[name] for name in selected_config.enabled_stages)
    cached = set(selected_config.cached_stages)
    for stage in stages:
        stage.cache_enabled = stage.name in cached
    return stages


class PreprocessingPipeline(Pipeline):
    """Core stock pipeline with safe ordering and execution reports."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: PreprocessingPipelineConfig | None = None,
        stages: Sequence[StockDataPreprocessor] | None = None,
        use_default_stages: bool = True,
        max_run_history: int = 100,
    ) -> None:
        super().__init__(paths=paths, max_run_history=max_run_history)
        self.config = config or PreprocessingPipelineConfig()
        self.last_report: PreprocessingRunReport | None = None
        selected = (
            default_preprocessors(self.config)
            if stages is None and use_default_stages
            else tuple(stages or ())
        )
        for stage in selected:
            self.add_preprocessor(stage)

    def add_stage(self, stage: PipelineStage) -> "PreprocessingPipeline":
        if not isinstance(stage, StockDataPreprocessor):
            raise TypeError("Preprocessing stages must inherit StockDataPreprocessor.")
        Pipeline.add_stage(self, stage)
        return self

    def add_preprocessor(self, stage: StockDataPreprocessor) -> "PreprocessingPipeline":
        """Append one typed stock preprocessing stage."""
        return self.add_stage(stage)

    def fit(self, data: StockData) -> "PreprocessingPipeline":
        self._execute_stock("fit", data)
        return self

    def transform(self, data: StockData) -> StockData:
        return self._require_stock_result(self._execute_stock("transform", data))

    def fit_transform(self, data: StockData) -> StockData:
        return self._require_stock_result(self._execute_stock("fit_transform", data))

    def run(self, data: StockData) -> StockData:
        operation: Operation = "transform" if self.is_fitted else "fit_transform"
        return self._require_stock_result(self._execute_stock(operation, data))

    def _execute_stock(self, operation: Operation, data: StockData) -> object:
        self._validate_stock(data)
        result: object = None
        try:
            if operation == "fit":
                result = Pipeline.fit(self, data)
            elif operation == "transform":
                result = Pipeline.transform(self, data)
            else:
                result = Pipeline.fit_transform(self, data)
            return result
        except (IranStockAIException, MissingValueConfigurationError):
            raise
        except Exception as error:
            source = data.provenance.source_path if data.provenance else None
            identity = f"symbol {data.symbol!r}"
            if source is not None:
                identity += f" from {source}"
            raise PreprocessingExecutionError(
                pipeline_name=type(self).__name__,
                operation=operation,
                input_identity=identity,
                cause=error,
            ) from error
        finally:
            output = result if isinstance(result, StockData) else None
            self.last_report = self._stock_report(data, output)

    def _stock_report(
        self,
        source_stock: StockData,
        result: StockData | None,
    ) -> PreprocessingRunReport | None:
        run = self.last_run
        if run is None:
            return None
        before = tuple(source_stock.data.columns)
        after = tuple(result.data.columns) if result is not None else before
        source = source_stock.provenance.source_path if source_stock.provenance else None
        return PreprocessingRunReport(
            pipeline_name=type(self).__name__,
            run_id=run.run_id,
            operation=run.operation,
            success=run.success,
            symbol=source_stock.symbol,
            source=source,
            rows_before=run.rows_before,
            rows_after=run.rows_after,
            columns_added=tuple(column for column in after if column not in before),
            columns_removed=tuple(column for column in before if column not in after),
            stage_names=tuple(stage.stage_name for stage in run.stages),
            stages=run.stages,
            duration_seconds=run.duration_seconds,
            error_type=run.error_type,
            message=run.message,
        )

    @staticmethod
    def _validate_stock(data: StockData) -> None:
        if not isinstance(data, StockData):
            raise TypeError(
                "PreprocessingPipeline requires StockData; "
                f"received {type(data).__name__}."
            )

    @staticmethod
    def _require_stock_result(result: object) -> StockData:
        if not isinstance(result, StockData):
            raise TypeError("A preprocessing stage returned a non-StockData result.")
        return cast(StockData, result).with_validation_policy(
            enforce_price_bounds=True,
            enforce_positive_prices=True,
            allow_missing_prices=False,
        )


class UniversePreprocessingPipeline(Pipeline):
    """Typed universe pipeline for cross-symbol calendar alignment."""

    def __init__(
        self,
        calendar: TradingCalendarConfig,
        paths: Paths = DEFAULT_PATHS,
        *,
        cache_alignment: bool = False,
        max_run_history: int = 100,
    ) -> None:
        super().__init__(paths=paths, max_run_history=max_run_history)
        self.calendar = calendar
        self.last_report: PreprocessingRunReport | None = None
        aligner = TradingCalendarAligner(calendar)
        aligner.cache_enabled = cache_alignment
        Pipeline.add_stage(self, aligner)

    def fit_transform(self, data: StockDictionary) -> StockDictionary:
        return self._execute_universe("fit_transform", data)

    def fit(self, data: StockDictionary) -> "UniversePreprocessingPipeline":
        self._execute_universe("fit", data)
        return self

    def transform(self, data: StockDictionary) -> StockDictionary:
        return self._execute_universe("transform", data)

    def run(self, data: StockDictionary) -> StockDictionary:
        operation: Operation = "transform" if self.is_fitted else "fit_transform"
        return self._execute_universe(operation, data)

    def _execute_universe(
        self,
        operation: Operation,
        data: StockDictionary,
    ) -> StockDictionary:
        if not isinstance(data, dict):
            raise TypeError("UniversePreprocessingPipeline requires a stock dictionary.")
        result: object = None
        try:
            if operation == "fit":
                Pipeline.fit(self, data)
                result = dict(data)
            elif operation == "transform":
                result = Pipeline.transform(self, data)
            else:
                result = Pipeline.fit_transform(self, data)
            if not isinstance(result, dict):
                raise TypeError("A universe preprocessing stage returned a non-dictionary.")
            return cast(StockDictionary, result)
        except IranStockAIException:
            raise
        except Exception as error:
            raise PreprocessingExecutionError(
                pipeline_name=type(self).__name__,
                operation=operation,
                input_identity=f"universe with {len(data)} symbols",
                cause=error,
            ) from error
        finally:
            run = self.last_run
            if run is not None:
                self.last_report = PreprocessingRunReport(
                    pipeline_name=type(self).__name__,
                    run_id=run.run_id,
                    operation=run.operation,
                    success=run.success,
                    symbol=None,
                    source=None,
                    rows_before=run.rows_before,
                    rows_after=run.rows_after,
                    columns_added=(),
                    columns_removed=(),
                    stage_names=tuple(stage.stage_name for stage in run.stages),
                    stages=run.stages,
                    duration_seconds=run.duration_seconds,
                    error_type=run.error_type,
                    message=run.message,
                )
