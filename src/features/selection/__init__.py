"""Explicit two-stage feature-selection architecture.

The unsupervised stage learns a target-independent candidate schema from
training-period features.  The supervised stage consumes that immutable
candidate schema and learns a target-, horizon-, and fold-specific projection.
"""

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
from .supervised_coordinator import (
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
