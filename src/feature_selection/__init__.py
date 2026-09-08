"""Top-level, explicit two-stage feature-selection architecture.

The unsupervised stage learns a target-independent candidate schema from
training-period features.  The supervised stage consumes that immutable
candidate schema and learns a target-, horizon-, and fold-specific projection.
"""

from .feature_selector import (
    BaseFeatureSelector,
    ConstantFeatureSelector,
    CorrelationSelector,
    EnsembleFeatureSelector,
    FeatureSelectionPipeline,
    FeatureSelectorConfig,
    MissingValueSelector,
    MutualInformationSelector,
    Partition,
    PredictionTask,
    RankingSelectionTarget,
    SelectionDecision,
    SelectionFitContext,
    SelectionResult,
    SHAPSelector,
    TrainingProvenance,
    XGBoostImportanceSelector,
)
from .artifacts import (
    SUPERVISED_SELECTION_SCHEMA_VERSION,
    UNSUPERVISED_SELECTION_SCHEMA_VERSION,
    SupervisedSelectionArtifactReader,
    SupervisedSelectionArtifactWriter,
    SupervisedSelectionSchema,
    SupervisedSelectionWriteResult,
    UnsupervisedSelectionArtifactReader,
    UnsupervisedSelectionArtifactWriter,
    UnsupervisedSelectionSchema,
    UnsupervisedSelectionWriteResult,
)
from .supervised import (
    SupervisedFeatureSelectionPipeline,
    SupervisedFeatureSelectorConfig,
)
from .sampling import (
    DeterministicTrainingSampler,
    SelectionSamplingConfig,
    SelectionSamplingResult,
)
from .supervised_coordinator import (
    PreparedFoldSelectionData,
    SupervisedFeatureSelectionCoordinator,
    SupervisedSelectionCoordinatorConfig,
    SupervisedSelectionReport,
    SupervisedSelectionResult,
)
from .unsupervised import (
    DuplicateFeatureSelector,
    LowVarianceFeatureSelector,
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionPipeline,
)
from .unsupervised_coordinator import (
    UnsupervisedFeatureSelectionCoordinator,
    UnsupervisedSelectionCoordinatorConfig,
    UnsupervisedSelectionReport,
    UnsupervisedSelectionResult,
)
from .coordinator import (
    SelectionKey,
    TwoStageFeatureSelectionCoordinator,
    TwoStageSelectionRunResult,
)

__all__ = [
    "SUPERVISED_SELECTION_SCHEMA_VERSION",
    "UNSUPERVISED_SELECTION_SCHEMA_VERSION",
    "BaseFeatureSelector",
    "ConstantFeatureSelector",
    "CorrelationSelector",
    "DuplicateFeatureSelector",
    "DeterministicTrainingSampler",
    "EnsembleFeatureSelector",
    "FeatureSelectionPipeline",
    "FeatureSelectorConfig",
    "LowVarianceFeatureSelector",
    "MissingValueSelector",
    "MutualInformationSelector",
    "Partition",
    "PredictionTask",
    "PreparedFoldSelectionData",
    "RankingSelectionTarget",
    "SelectionKey",
    "SelectionDecision",
    "SelectionFitContext",
    "SelectionResult",
    "SelectionSamplingConfig",
    "SelectionSamplingResult",
    "SHAPSelector",
    "SupervisedFeatureSelectionCoordinator",
    "SupervisedFeatureSelectionPipeline",
    "SupervisedFeatureSelectorConfig",
    "SupervisedSelectionArtifactReader",
    "SupervisedSelectionArtifactWriter",
    "SupervisedSelectionCoordinatorConfig",
    "SupervisedSelectionReport",
    "SupervisedSelectionResult",
    "SupervisedSelectionSchema",
    "SupervisedSelectionWriteResult",
    "TwoStageFeatureSelectionCoordinator",
    "TwoStageSelectionRunResult",
    "TrainingProvenance",
    "UnsupervisedFeatureSelectionConfig",
    "UnsupervisedFeatureSelectionCoordinator",
    "UnsupervisedFeatureSelectionPipeline",
    "UnsupervisedSelectionArtifactReader",
    "UnsupervisedSelectionArtifactWriter",
    "UnsupervisedSelectionCoordinatorConfig",
    "UnsupervisedSelectionReport",
    "UnsupervisedSelectionResult",
    "UnsupervisedSelectionSchema",
    "UnsupervisedSelectionWriteResult",
    "XGBoostImportanceSelector",
]
