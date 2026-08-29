"""Supported preprocessing API for validated Iranian stock histories.

Consumers should import stages, configuration objects, reports, and domain
exceptions from this package namespace. Implementation helpers remain private
to their modules so internal refactoring does not expand the supported API.
"""

from src.core.duplicates import DuplicateResolutionConfig

from .adjustment import (
    CORPORATE_ACTION_REPORT_ATTR,
    PRICE_ADJUSTMENT_FACTOR,
    VALUE_ADJUSTMENT_FACTOR,
    VOLUME_ADJUSTMENT_FACTOR,
    ActionType,
    CorporateAction,
    CorporateActionAdjuster,
    CorporateActionConfig,
    CorporateActionReport,
)
from .alignment import (
    CALENDAR_ALIGNMENT_REPORT_ATTR,
    IS_LISTED,
    IS_MISSING_OBSERVATION,
    IS_OBSERVED,
    CalendarAlignmentReport,
    TradingCalendarAligner,
    TradingCalendarConfig,
)
from .base import BasePreprocessor, StockDataPreprocessor
from .artifact_writer import (
    PROCESSED_ARTIFACT_FORMAT_VERSION,
    PROCESSED_ARTIFACT_SCHEMA_VERSION,
    ProcessedDataReader,
    ProcessedDataReadResult,
    ProcessedDataWriter,
    ProcessedDataWriterConfig,
    ProcessedDataWriteResult,
)
from .cleaning import DataCleaner, DataCleaningConfig
from .coordinator import (
    BoundedPreprocessingConfig,
    BoundedPreprocessingCoordinator,
    BoundedPreprocessingReport,
    BoundedPreprocessingResult,
    SymbolPreprocessingFailure,
    SymbolPreprocessingResult,
    UniversePreprocessingConfig,
    UniversePreprocessingCoordinator,
    UniversePreprocessingReport,
    UniversePreprocessingResult,
    UniversePreprocessingError,
)
from .duplicate_handler import DuplicateHandler
from .exceptions import (
    CalendarAlignmentError,
    CorporateActionError,
    DataQualityError,
    FinancialDataValidationError,
    FinancialViolation,
    MissingValueConfigurationError,
    MissingValueError,
    MissingValueIssue,
    PreprocessingExecutionError,
    ResamplingError,
)
from .filtering import LiquidityAction, LiquidityFilter, LiquidityFilterConfig
from .missing_values import MissingStrategy, MissingValueConfig, MissingValueHandler
from .normalization import PriceNormalizationConfig, PriceNormalizer
from .outliers import OutlierDetectionConfig, OutlierDetector
from .preprocessing_pipeline import (
    CANONICAL_STAGE_ORDER,
    SAFE_DEFAULT_STAGES,
    PreprocessingPipeline,
    PreprocessingPipelineConfig,
    PreprocessingRunReport,
    StageName,
    UniversePreprocessingPipeline,
    default_preprocessors,
)
from .quality_report import (
    ColumnQuality,
    DataQualityConfig,
    DataQualityIssue,
    DataQualityReport,
    DataQualitySummary,
    EnforcementLevel,
    QualitySeverity,
    QualityStatus,
)
from .resampling import (
    RESAMPLING_REPORT_ATTR,
    BarDatePolicy,
    OHLCVResampler,
    OHLCVResamplerConfig,
    OptionalColumnPolicy,
    ResamplingReport,
)
from .validation import FinancialDataValidator, FinancialValidationConfig


__all__ = (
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
    "ProcessedDataReader",
    "ProcessedDataReadResult",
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
    "UniversePreprocessingPipeline",
    "UniversePreprocessingConfig",
    "UniversePreprocessingCoordinator",
    "UniversePreprocessingReport",
    "UniversePreprocessingResult",
    "UniversePreprocessingError",
    "VALUE_ADJUSTMENT_FACTOR",
    "VOLUME_ADJUSTMENT_FACTOR",
    "default_preprocessors",
)
