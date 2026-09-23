"""
Core objects used throughout the Iran Stock AI project.
"""

from .stock_data import StockData
from .artifacts import (
    ARTIFACT_CONTRACT_VERSION,
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from .ohlc_validation import (
    OHLC_COLUMNS,
    OHLCViolation,
    OHLCValidationConfig,
    VALIDATED_OHLC_FRAME_CACHE_KEY,
    ValidatedOHLCFrameEntry,
    inspect_ohlc_frame,
    validate_ohlc_frame,
)
from .provenance import (
    DATAFRAME_PROVENANCE_ATTR,
    SourceProvenance,
    configuration_fingerprint,
)
from .dataset import (
    Dataset,
    DatasetMetadata,
    DatasetSchema,
    DatasetSplit,
    FoldBoundaries,
)
from .prediction import PredictionResult
from .results import (
    ClassificationMetrics,
    EvaluationResult,
    QuantileMetrics,
    RankingMetrics,
    TrainingResult,
)
from .pipeline import Pipeline
from .registry import Registry
from .cache import CacheIdentity, CacheManager, CacheMetadata, fingerprint
from .stage import PipelineStage
from .dependency import DependencyManager
from .metadata import PipelineRunMetadata, StageMetadata
from .exceptions import (
    ArtifactContractError,
    DataValidationError,
    DatasetBuildError,
    DuplicateDateError,
    DuplicateRegistrationError,
    FeatureGenerationError,
    ModelTrainingError,
    PredictionError,
    RegistrationNotFoundError,
    RegistryError,
)
from .duplicates import (
    DUPLICATE_RESOLUTION_REPORT_ATTR,
    DuplicateDatePolicy,
    DuplicateResolutionConfig,
    DuplicateResolutionReport,
    OptionalColumnPolicy,
    resolve_duplicate_dates,
)
from .context import Context
from .base import BaseComponent, BaseModel
from .types import (
    DataFrame,
    DateLike,
    FeatureList,
    FeatureNames,
    OptionalDataFrame,
    PathLikeValue,
    RankingGroup,
    SampleWeight,
    StockDictionary,
    Symbol,
    Target,
    TradingTimestamp,
)

from .run_manifest import (
    RunManifest as RunManifest,
    RunManifestStore as RunManifestStore,
    RunOutput as RunOutput,
    RunReference as RunReference,
    RunStage as RunStage,
)
