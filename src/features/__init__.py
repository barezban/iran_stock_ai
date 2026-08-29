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
)
from .disk_cross_sectional import (
    DiskBackedCrossSectionalCoordinator,
    DiskCrossSectionalConfig,
    DiskCrossSectionalReport,
)
from .selection_artifact import (
    SELECTED_FEATURE_SCHEMA_VERSION,
    SelectedFeatureArtifactReader,
    SelectedFeatureArtifactWriter,
    SelectedFeatureSchema,
    SelectedFeatureWriteResult,
)


def __getattr__(name: str):
    """Lazily expose selection coordinators without import cycles."""
    two_stage_names = {
        "DuplicateFeatureSelector",
        "LowVarianceFeatureSelector",
        "SupervisedFeatureSelectionPipeline",
        "SupervisedFeatureSelectionCoordinator",
        "SupervisedFeatureSelectorConfig",
        "SupervisedSelectionArtifactReader",
        "SupervisedSelectionArtifactWriter",
        "SupervisedSelectionCoordinatorConfig",
        "SupervisedSelectionSchema",
        "TwoStageFeatureSelectionCoordinator",
        "TwoStageSelectionRunResult",
        "UnsupervisedFeatureSelectionConfig",
        "UnsupervisedFeatureSelectionCoordinator",
        "UnsupervisedFeatureSelectionPipeline",
        "UnsupervisedSelectionArtifactReader",
        "UnsupervisedSelectionArtifactWriter",
        "UnsupervisedSelectionCoordinatorConfig",
        "UnsupervisedSelectionSchema",
    }
    if name in two_stage_names:
        from . import selection

        return getattr(selection, name)
    legacy_supervised_names = {
        "SupervisedFeatureSelectionConfig",
        "SupervisedFeatureSelectionReport",
        "SupervisedFeatureSelectionResult",
    }
    if name in legacy_supervised_names:
        from . import supervised_selection

        return getattr(supervised_selection, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
