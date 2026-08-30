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
