"""Leakage-safe supervised dataset construction for model development."""

from src.validation import (
    DatasetBuilderConfig,
    ExpandingWindowSplitReport,
    ExpandingWindowSplitResult,
    ExpandingWindowSplitter,
    FeatureJoinInput,
    FeatureSetMapping,
    FeatureTargetJoinReport,
    FeatureTargetJoinResult,
    FeatureTargetJoiner,
    HorizonSplitSummary,
    JoinedObservationTable,
    ObservationTableSchema,
    WalkForwardFold,
    WalkForwardPlan,
)
from .contracts import (
    FoldRankingGroups,
    HorizonFoldDataset,
    RankingGroup,
    RankingGroupSet,
)
from .leakage import (
    LeakageAuditReport,
    LeakageGuard,
    LeakageGuardResult,
    LeakageSafeFold,
    SplitLeakageSummary,
)
from .ranking_groups import (
    RankingGroupBuilder,
    RankingGroupBuildReport,
    RankingGroupBuildResult,
    SplitRankingGroupSummary,
)
from .materializer import (
    FoldDatasetMaterializationReport,
    FoldDatasetMaterializationResult,
    FoldDatasetMaterializer,
    SplitMaterializationSummary,
)
from .coordinator import (
    FoldDatasetBuildReport,
    WalkForwardDatasetBuilder,
    WalkForwardDatasetBuildReport,
    WalkForwardDatasetBuildResult,
    PersistedWalkForwardDatasetBuildResult,
)
from .artifact_writer import (
    FOLD_DATASET_SCHEMA_VERSION,
    FoldDatasetArtifactReader,
    FoldDatasetArtifactWriter,
    FoldDatasetWriteResult,
    FoldDatasetWriterConfig,
)
from .selected_feature_input import (
    SelectedFeatureInputLoader,
    SelectedFeatureInputResult,
    SelectedFeaturePartitionReadResult,
    SelectedFeatureReadFilter,
    SelectedFeatureValueReader,
)
from .model_contracts import ModelDatasetKey, TargetFoldDataset
from .model_materializer import (
    TargetFoldDatasetMaterializer,
    TargetFoldMaterializationReport,
    TargetFoldMaterializationResult,
)
from .model_artifact import (
    MODEL_DATASET_SCHEMA_VERSION,
    ModelDatasetArtifactReader,
    ModelDatasetArtifactWriter,
    ModelDatasetWriteResult,
)
from .supervised_dataset import (
    ModelDatasetBuildReport,
    SupervisedDatasetBuildResult,
    SupervisedWalkForwardDatasetBuilder,
)

__all__ = [
    "DatasetBuilderConfig",
    "FoldRankingGroups",
    "HorizonFoldDataset",
    "RankingGroup",
    "RankingGroupSet",
    "WalkForwardFold",
    "WalkForwardPlan",
    "FeatureJoinInput",
    "FeatureSetMapping",
    "FeatureTargetJoinReport",
    "FeatureTargetJoinResult",
    "FeatureTargetJoiner",
    "JoinedObservationTable",
    "ObservationTableSchema",
    "ExpandingWindowSplitReport",
    "ExpandingWindowSplitResult",
    "ExpandingWindowSplitter",
    "HorizonSplitSummary",
    "LeakageAuditReport",
    "LeakageGuard",
    "LeakageGuardResult",
    "LeakageSafeFold",
    "SplitLeakageSummary",
    "RankingGroupBuilder",
    "RankingGroupBuildReport",
    "RankingGroupBuildResult",
    "SplitRankingGroupSummary",
    "FoldDatasetMaterializationReport",
    "FoldDatasetMaterializationResult",
    "FoldDatasetMaterializer",
    "SplitMaterializationSummary",
    "FoldDatasetBuildReport",
    "WalkForwardDatasetBuilder",
    "WalkForwardDatasetBuildReport",
    "WalkForwardDatasetBuildResult",
    "PersistedWalkForwardDatasetBuildResult",
    "FOLD_DATASET_SCHEMA_VERSION",
    "FoldDatasetArtifactReader",
    "FoldDatasetArtifactWriter",
    "FoldDatasetWriteResult",
    "FoldDatasetWriterConfig",
    "SelectedFeatureInputLoader",
    "SelectedFeatureInputResult",
    "SelectedFeaturePartitionReadResult",
    "SelectedFeatureReadFilter",
    "SelectedFeatureValueReader",
    "ModelDatasetKey",
    "TargetFoldDataset",
    "TargetFoldDatasetMaterializer",
    "TargetFoldMaterializationReport",
    "TargetFoldMaterializationResult",
    "MODEL_DATASET_SCHEMA_VERSION",
    "ModelDatasetArtifactReader",
    "ModelDatasetArtifactWriter",
    "ModelDatasetWriteResult",
    "ModelDatasetBuildReport",
    "SupervisedDatasetBuildResult",
    "SupervisedWalkForwardDatasetBuilder",
]
