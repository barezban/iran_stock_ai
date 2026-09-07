"""Registry-independent production refitting contracts and services."""

from .configuration import (
    FeatureRankAggregation,
    ParameterAggregation,
    ProductionCalibrationSplitConfig,
    ProductionFeatureSchemaConfig,
    ProductionParameterSelectionConfig,
    ProductionRankingRefitConfig,
    ProductionRefitConfig,
    RefitErrorPolicy,
)
from .contracts import (
    FrozenFeatureSchema,
    ParameterScalar,
    ParameterValue,
    ProductionModelKey,
    ProductionModelReference,
    ProductionRefitKey,
    ProductionRefitPlan,
    ProductionRefitRun,
    ProductionTrainingSpec,
    SelectedParameterSet,
)
from .parameter_selection import ProductionParameterSelector
from .observations import (
    ProductionObservationBuildReport,
    ProductionObservationBuildResult,
    ProductionObservationSet,
    ProductionRefitObservationBuilder,
)
from .feature_schema_selection import (
    PersistedFoldSelectionReader,
    ProductionFeatureSchemaSelector,
)
from .calibration_split import (
    CalibrationObservationPartition,
    CalibrationPartitionRole,
    TemporalCalibrationSplit,
    TemporalClassifierCalibrationSplitter,
)
from .persistence import (
    LoadedProductionModel,
    PRODUCTION_EVIDENCE_PAYLOAD,
    PRODUCTION_MODEL_FORMAT_VERSION,
    PRODUCTION_MODEL_SCHEMA_VERSION,
    PRODUCTION_NATIVE_PAYLOAD,
    ProductionModelArtifactReader,
    ProductionModelArtifactWriter,
    ProductionModelArtifactWriterConfig,
)
from .training import (
    ProductionClassifierRefitter,
    ProductionEstimatorRefitter,
    ProductionQuantileRefitter,
    ProductionRankerRefitter,
)
from .training_contracts import ProductionModelFitReport, ProductionModelFitResult

__all__ = [
    "FeatureRankAggregation",
    "FrozenFeatureSchema",
    "CalibrationObservationPartition",
    "CalibrationPartitionRole",
    "PersistedFoldSelectionReader",
    "ParameterAggregation",
    "ParameterScalar",
    "ParameterValue",
    "LoadedProductionModel",
    "PRODUCTION_EVIDENCE_PAYLOAD",
    "PRODUCTION_MODEL_FORMAT_VERSION",
    "PRODUCTION_MODEL_SCHEMA_VERSION",
    "PRODUCTION_NATIVE_PAYLOAD",
    "ProductionCalibrationSplitConfig",
    "ProductionFeatureSchemaConfig",
    "ProductionFeatureSchemaSelector",
    "ProductionModelKey",
    "ProductionModelArtifactReader",
    "ProductionModelArtifactWriter",
    "ProductionModelArtifactWriterConfig",
    "ProductionModelFitReport",
    "ProductionModelFitResult",
    "ProductionModelReference",
    "ProductionObservationBuildReport",
    "ProductionObservationBuildResult",
    "ProductionObservationSet",
    "ProductionParameterSelectionConfig",
    "ProductionParameterSelector",
    "ProductionRankingRefitConfig",
    "ProductionRefitConfig",
    "ProductionRefitKey",
    "ProductionRefitPlan",
    "ProductionRefitRun",
    "ProductionRefitObservationBuilder",
    "ProductionTrainingSpec",
    "ProductionClassifierRefitter",
    "ProductionEstimatorRefitter",
    "ProductionQuantileRefitter",
    "ProductionRankerRefitter",
    "RefitErrorPolicy",
    "SelectedParameterSet",
    "TemporalCalibrationSplit",
    "TemporalClassifierCalibrationSplitter",
]
