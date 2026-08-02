"""
Core objects used throughout the Iran Stock AI project.
"""

from .stock_data import StockData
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
    DataValidationError,
    DuplicateRegistrationError,
    FeatureGenerationError,
    ModelTrainingError,
    PredictionError,
    RegistrationNotFoundError,
    RegistryError,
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
