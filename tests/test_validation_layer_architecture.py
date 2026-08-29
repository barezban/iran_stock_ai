"""Architecture tests for neutral walk-forward validation ownership."""

from src import dataset_builder
from src.validation import (
    DatasetBuilderConfig,
    ExpandingWindowSplitter,
    FeatureTargetJoiner,
    JoinedObservationTable,
    WalkForwardFold,
    WalkForwardPlan,
)


def test_validation_layer_owns_generic_supervised_fold_contracts() -> None:
    assert WalkForwardFold.__module__ == "src.validation.walk_forward_contracts"
    assert WalkForwardPlan.__module__ == "src.validation.walk_forward_contracts"
    assert ExpandingWindowSplitter.__module__ == "src.validation.expanding_window"
    assert FeatureTargetJoiner.__module__ == "src.validation.supervised_observations"
    assert JoinedObservationTable.__module__ == "src.validation.supervised_observations"


def test_dataset_builder_public_api_is_a_compatible_reexport() -> None:
    assert dataset_builder.DatasetBuilderConfig is DatasetBuilderConfig
    assert dataset_builder.WalkForwardFold is WalkForwardFold
    assert dataset_builder.WalkForwardPlan is WalkForwardPlan
    assert dataset_builder.ExpandingWindowSplitter is ExpandingWindowSplitter
    assert dataset_builder.FeatureTargetJoiner is FeatureTargetJoiner
