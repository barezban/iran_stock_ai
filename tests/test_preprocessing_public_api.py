"""Contract tests for the supported :mod:`src.preprocessing` API."""

from __future__ import annotations

import src.preprocessing as preprocessing


EXPECTED_PUBLIC_API = {
    "ActionType",
    "BarDatePolicy",
    "BasePreprocessor",
    "BoundedPreprocessingConfig",
    "BoundedPreprocessingCoordinator",
    "BoundedPreprocessingReport",
    "BoundedPreprocessingResult",
    "CALENDAR_ALIGNMENT_REPORT_ATTR",
    "CANONICAL_STAGE_ORDER",
    "CORPORATE_ACTION_REPORT_ATTR",
    "CalendarAlignmentError",
    "CalendarAlignmentReport",
    "ColumnQuality",
    "CorporateAction",
    "CorporateActionAdjuster",
    "CorporateActionConfig",
    "CorporateActionError",
    "CorporateActionReport",
    "DataCleaner",
    "DataCleaningConfig",
    "DataQualityConfig",
    "DataQualityError",
    "DataQualityIssue",
    "DataQualityReport",
    "DataQualitySummary",
    "DuplicateHandler",
    "DuplicateResolutionConfig",
    "EnforcementLevel",
    "FinancialDataValidationError",
    "FinancialDataValidator",
    "FinancialValidationConfig",
    "FinancialViolation",
    "IS_LISTED",
    "IS_MISSING_OBSERVATION",
    "IS_OBSERVED",
    "LiquidityAction",
    "LiquidityFilter",
    "LiquidityFilterConfig",
    "MissingStrategy",
    "MissingValueConfig",
    "MissingValueConfigurationError",
    "MissingValueError",
    "MissingValueHandler",
    "MissingValueIssue",
    "OHLCVResampler",
    "OHLCVResamplerConfig",
    "OptionalColumnPolicy",
    "OutlierDetectionConfig",
    "OutlierDetector",
    "PRICE_ADJUSTMENT_FACTOR",
    "PROCESSED_ARTIFACT_FORMAT_VERSION",
    "PROCESSED_ARTIFACT_SCHEMA_VERSION",
    "PreprocessingExecutionError",
    "PreprocessingPipeline",
    "PreprocessingPipelineConfig",
    "PreprocessingRunReport",
    "PriceNormalizationConfig",
    "PriceNormalizer",
    "ProcessedDataReadResult",
    "ProcessedDataReader",
    "ProcessedDataWriteResult",
    "ProcessedDataWriter",
    "ProcessedDataWriterConfig",
    "QualitySeverity",
    "QualityStatus",
    "RESAMPLING_REPORT_ATTR",
    "ResamplingError",
    "ResamplingReport",
    "SAFE_DEFAULT_STAGES",
    "StageName",
    "StockDataPreprocessor",
    "SymbolPreprocessingFailure",
    "SymbolPreprocessingResult",
    "TradingCalendarAligner",
    "TradingCalendarConfig",
    "UniversePreprocessingConfig",
    "UniversePreprocessingCoordinator",
    "UniversePreprocessingError",
    "UniversePreprocessingReport",
    "UniversePreprocessingResult",
    "UniversePreprocessingPipeline",
    "VALUE_ADJUSTMENT_FACTOR",
    "VOLUME_ADJUSTMENT_FACTOR",
    "default_preprocessors",
}


def test_public_api_is_complete_and_every_export_resolves() -> None:
    assert set(preprocessing.__all__) == EXPECTED_PUBLIC_API
    assert all(hasattr(preprocessing, name) for name in preprocessing.__all__)


def test_public_exports_are_unique_and_do_not_leak_module_helpers() -> None:
    assert len(preprocessing.__all__) == len(set(preprocessing.__all__))
    assert "Operation" not in preprocessing.__all__
    assert "pd" not in preprocessing.__all__
    assert "np" not in preprocessing.__all__


def test_public_stage_factories_return_supported_types() -> None:
    stages = preprocessing.default_preprocessors()

    assert stages
    assert all(
        isinstance(stage, preprocessing.StockDataPreprocessor) for stage in stages
    )
    assert tuple(stage.name for stage in stages) == preprocessing.SAFE_DEFAULT_STAGES


def test_public_configuration_defaults_are_constructible() -> None:
    assert preprocessing.PreprocessingPipelineConfig().enabled_stages
    assert preprocessing.DuplicateResolutionConfig().policy == "error"
    assert preprocessing.OHLCVResamplerConfig().frequency == "W-WED"
    assert preprocessing.DataQualityConfig().max_examples > 0
