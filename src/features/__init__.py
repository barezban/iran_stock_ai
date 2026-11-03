"""
Feature Engineering Package

Every feature generator should inherit from BaseFeatureGenerator
and be registered using FeatureRegistry.

Typical usage
-------------
from src.features.pipeline import FeaturePipeline
from src.features.price_action import PriceActionFeatures

pipeline = FeaturePipeline()
pipeline.add(PriceActionFeatures())

df = pipeline.transform(df)
"""

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
    FeatureSet,
)
from .artifact_io import (
    FEATURE_ARTIFACT_FORMAT_VERSION,
    FEATURE_ARTIFACT_SCHEMA_VERSION,
    FeatureDataReader,
    FeatureDataReadResult,
    FeatureDataWriter,
    FeatureDataWriterConfig,
    FeatureDataWriteResult,
)
from .causality import (
    TemporalLeakageError,
    assert_prefix_invariant,
    confirmed_pivot,
    decayed_event_strength,
)
from .configuration import SUPPORTED_FLOAT_DTYPES
from .disk_coordinator import (
    DiskBackedFeatureCoordinator,
    DiskFeatureCoordinatorConfig,
    DiskFeatureGenerationError,
    DiskFeatureGenerationReport,
    DiskFeatureGenerationResult,
    SymbolFeatureArtifactFailure,
    SymbolFeatureArtifactResult,
)

from .registry import FeatureRegistry
from .pipeline import (
    FeaturePipeline,
    FeaturePipelineConfig,
    FeaturePipelineReport,
    FeatureStageResult,
)
from .universe_pipeline import (
    SymbolFeatureFailure,
    UniverseFeatureConfig,
    UniverseFeatureGenerationError,
    UniverseFeaturePipeline,
    UniverseFeatureReport,
    UniverseFeatureResult,
)
from .cross_sectional_pipeline import (
    CrossSectionalFeaturePipeline,
    PanelSymbolInput,
    PanelUniverseInput,
)
from .cross_sectional_artifact import (
    CROSS_SECTIONAL_ARTIFACT_FORMAT_VERSION,
    CROSS_SECTIONAL_ARTIFACT_NAME,
    CROSS_SECTIONAL_ARTIFACT_SCHEMA_VERSION,
    CrossSectionalArtifactReader,
    CrossSectionalArtifactWriteResult,
    CrossSectionalArtifactWriter,
    CrossSectionalArtifactWriterConfig,
    CrossSectionalPartitionReadResult,
    FeatureProjection,
    VerifiedFeaturePanel,
)
from .disk_cross_sectional import (
    DiskBackedCrossSectionalCoordinator,
    DiskCrossSectionalConfig,
    DiskCrossSectionalReport,
)

__all__ = [
    "BaseFeatureGenerator",
    "CROSS_SECTIONAL_ARTIFACT_FORMAT_VERSION",
    "CROSS_SECTIONAL_ARTIFACT_NAME",
    "CROSS_SECTIONAL_ARTIFACT_SCHEMA_VERSION",
    "CrossSectionalArtifactReader",
    "CrossSectionalArtifactWriteResult",
    "CrossSectionalArtifactWriter",
    "CrossSectionalArtifactWriterConfig",
    "CrossSectionalFeaturePipeline",
    "CrossSectionalPartitionReadResult",
    "FeatureProjection",
    "VerifiedFeaturePanel",
    "DiskBackedCrossSectionalCoordinator",
    "DiskBackedFeatureCoordinator",
    "DiskCrossSectionalConfig",
    "DiskCrossSectionalReport",
    "DiskFeatureCoordinatorConfig",
    "DiskFeatureGenerationError",
    "DiskFeatureGenerationReport",
    "DiskFeatureGenerationResult",
    "FEATURE_ARTIFACT_FORMAT_VERSION",
    "FEATURE_ARTIFACT_SCHEMA_VERSION",
    "FeatureContext",
    "FeatureDataReadResult",
    "FeatureDataReader",
    "FeatureDataWriteResult",
    "FeatureDataWriter",
    "FeatureDataWriterConfig",
    "FeatureMetadata",
    "FeaturePipeline",
    "FeaturePipelineConfig",
    "FeaturePipelineReport",
    "FeatureRegistry",
    "FeatureSet",
    "FeatureStageResult",
    "PanelSymbolInput",
    "PanelUniverseInput",
    "SUPPORTED_FLOAT_DTYPES",
    "SymbolFeatureArtifactFailure",
    "SymbolFeatureArtifactResult",
    "SymbolFeatureFailure",
    "TemporalLeakageError",
    "UniverseFeatureConfig",
    "UniverseFeatureGenerationError",
    "UniverseFeaturePipeline",
    "UniverseFeatureReport",
    "UniverseFeatureResult",
    "assert_prefix_invariant",
    "confirmed_pivot",
    "decayed_event_strength",
]
