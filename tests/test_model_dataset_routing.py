"""Tests for sequential model-dataset inspection and target routing."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from config.constants import TARGET_RELEVANCE
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.dataset import Dataset, DatasetMetadata, DatasetSplit
from src.core.exceptions import ArtifactContractError
from src.dataset_builder import ModelDatasetKey, TargetFoldDataset
from src.models import (
    ModelDatasetCatalog,
    ModelDatasetDescriptor,
    ModelDatasetInputLoader,
    ModelFamily,
    ModelTargetRouter,
    ModelTrainingConfig,
    RankingModelConfig,
)
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)
from src.validation import WalkForwardFold


def _reference(
    stage: ArtifactStage,
    name: str,
    marker: int,
) -> ArtifactReference:
    digest = f"{marker:064x}"
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference(marker: int = 100) -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=f"{marker:064x}",
        dataset_name="market_targets",
        manifest_path=f"targets/{marker}/manifest.json",
        manifest_sha256=f"{marker + 1:064x}",
        schema_version="1",
        data_fingerprint=f"{marker + 2:064x}",
    )


def _family(config: TargetConfig, target_name: str) -> ModelFamily:
    columns = TargetNameSchema(config).for_horizon(config.horizons[0])
    if target_name in columns.quantile_regression:
        return ModelFamily.QUANTILE
    if target_name in columns.classification:
        return ModelFamily.CLASSIFICATION
    return ModelFamily.RANKING


def _descriptor(
    config: TargetConfig,
    target_reference: TargetDatasetReference,
    target_name: str,
    marker: int,
    *,
    fold_id: int = 0,
) -> ModelDatasetDescriptor:
    key = ModelDatasetKey(target_name, config.horizons[0], fold_id)
    family = _family(config, target_name)
    return ModelDatasetDescriptor(
        key=key,
        reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{target_name}:h{key.horizon}:f{fold_id}",
            marker,
        ),
        selection_reference=_reference(
            ArtifactStage.FEATURES,
            f"supervised_selection:{target_name}-h{key.horizon}-f{fold_id}",
            marker + 100,
        ),
        target_reference=target_reference,
        target_config=config,
        family=family,
        dataset_fingerprint=f"{marker + 200:064x}",
        feature_columns=(f"Feature_{target_name}",),
        model_target_name=(
            TARGET_RELEVANCE_GRADE if family is ModelFamily.RANKING else target_name
        ),
        training_cutoff="2024-12-30",
        rows=(100, 20, 20),
    )


def _complete_catalog(config: TargetConfig | None = None) -> ModelDatasetCatalog:
    config = config or TargetConfig(horizons=(5,))
    target_reference = _target_reference()
    descriptors = {}
    for marker, target_name in enumerate(
        TargetNameSchema(config).all_target_columns,
        start=1,
    ):
        descriptor = _descriptor(
            config,
            target_reference,
            target_name,
            marker,
        )
        descriptors[descriptor.key] = descriptor
    return ModelDatasetCatalog(descriptors)


def _split(
    dates: pd.DatetimeIndex,
    target_name: str,
    values: tuple[float, ...],
) -> DatasetSplit:
    index = pd.RangeIndex(len(dates))
    return DatasetSplit(
        X=pd.DataFrame({"FeatureA": range(len(dates))}, index=index),
        y=pd.Series(values, index=index, name=target_name),
        dates=pd.Series(dates, index=index, name="Date"),
        symbols=pd.Series(["A"] * len(dates), index=index, name="Symbol"),
    )


def _target_fold_dataset(selection_reference: ArtifactReference) -> TargetFoldDataset:
    target_name = TargetNameSchema(TargetConfig(horizons=(5,))).all_target_columns[0]
    train_dates = pd.date_range("2024-01-01", periods=3, freq="D")
    validation_dates = pd.date_range("2024-02-01", periods=2, freq="D")
    test_dates = pd.date_range("2024-03-01", periods=2, freq="D")
    fold = WalkForwardFold(
        fold_id=0,
        horizon=5,
        train_dates=train_dates,
        validation_dates=validation_dates,
        test_dates=test_dates,
    )
    dataset = Dataset(
        train=_split(train_dates, target_name, (0.1, 0.2, 0.3)),
        validation=_split(validation_dates, target_name, (0.2, 0.3)),
        test=_split(test_dates, target_name, (0.3, 0.4)),
        metadata=DatasetMetadata(
            fold_id=0,
            forecast_horizon=5,
            training_cutoff=train_dates[-1],
        ),
    )
    return TargetFoldDataset(
        key=ModelDatasetKey(target_name, 5, 0),
        fold=fold,
        dataset=dataset,
        selected_features=("FeatureA",),
        selection_reference=selection_reference,
    )


def test_router_emits_three_joint_quantile_two_classifier_and_one_ranker_specs() -> (
    None
):
    catalog = _complete_catalog()
    plan = ModelTargetRouter(ModelTrainingConfig()).route(catalog)

    families = [spec.key.family for spec in plan.specifications]
    assert families.count(ModelFamily.QUANTILE) == 3
    assert families.count(ModelFamily.CLASSIFICATION) == 2
    assert families.count(ModelFamily.RANKING) == 1
    assert len(plan.specifications) == 6
    assert all(
        spec.key.quantiles == (0.1, 0.5, 0.9)
        for spec in plan.specifications
        if spec.key.family is ModelFamily.QUANTILE
    )


def test_router_emits_schema_v2_four_quantile_two_classifier_and_one_ranker_specs() -> (
    None
):
    config = TargetConfig(horizons=(5,), schema_version="2")
    schema = TargetNameSchema(config).for_horizon(5)

    plan = ModelTargetRouter(ModelTrainingConfig()).route(_complete_catalog(config))

    by_family = {
        family: {
            spec.key.target_name
            for spec in plan.specifications
            if spec.key.family is family
        }
        for family in ModelFamily
    }
    assert len(plan.specifications) == 7
    assert by_family[ModelFamily.QUANTILE] == set(schema.quantile_regression)
    assert by_family[ModelFamily.CLASSIFICATION] == set(schema.classification)
    assert by_family[ModelFamily.RANKING] == set(schema.ranking)
    assert all(
        spec.key.quantiles == (0.1, 0.5, 0.9)
        for spec in plan.specifications
        if spec.key.family is ModelFamily.QUANTILE
    )


def test_router_emits_schema_v3_two_quantile_two_classifier_and_one_ranker_specs() -> (
    None
):
    config = TargetConfig(
        horizons=(5,),
        schema_version="3",
        relevance_formula_version="3",
    )
    schema = TargetNameSchema(config).for_horizon(5)

    plan = ModelTargetRouter(ModelTrainingConfig()).route(_complete_catalog(config))

    by_family = {
        family: {
            spec.key.target_name
            for spec in plan.specifications
            if spec.key.family is family
        }
        for family in ModelFamily
    }
    assert len(plan.specifications) == 5
    assert by_family[ModelFamily.QUANTILE] == set(schema.quantile_regression)
    assert by_family[ModelFamily.CLASSIFICATION] == set(schema.classification)
    assert by_family[ModelFamily.RANKING] == set(schema.ranking)


def test_router_uses_dynamic_target_schema_and_relevance_grade() -> None:
    catalog = _complete_catalog()
    plan = ModelTargetRouter().route(catalog)
    ranker = next(
        spec for spec in plan.specifications if spec.key.family is ModelFamily.RANKING
    )
    classifiers = {
        spec.key.target_name
        for spec in plan.specifications
        if spec.key.family is ModelFamily.CLASSIFICATION
    }
    schema = TargetNameSchema(catalog.target_config).for_horizon(5)

    assert classifiers == set(schema.classification)
    assert ranker.key.target_name == TARGET_RELEVANCE
    assert ranker.model_target_name == TARGET_RELEVANCE_GRADE


def test_router_requires_target_derived_relevance_grade_maximum() -> None:
    target_config = TargetConfig(horizons=(5,), relevance_grade_count=8)
    catalog = _complete_catalog(target_config)

    with pytest.raises(ValueError, match=r"relevance-grade maximum \(7\)"):
        ModelTargetRouter().route(catalog)

    model_config = ModelTrainingConfig(
        ranking=RankingModelConfig(maximum_relevance_grade=7)
    )
    plan = ModelTargetRouter(model_config).route(catalog)

    assert len(plan.specifications) == 6


def test_router_rejects_incomplete_target_coverage() -> None:
    complete = _complete_catalog()
    values = dict(complete.datasets)
    values.pop(next(iter(values)))

    with pytest.raises(ValueError, match="Incomplete model target coverage"):
        ModelTargetRouter().route(ModelDatasetCatalog(values))


def test_catalog_rejects_mixed_target_generations() -> None:
    complete = _complete_catalog()
    values = dict(complete.datasets)
    key = next(iter(values))
    values[key] = _descriptor(
        complete.target_config,
        _target_reference(500),
        key.target_name,
        500,
    )

    with pytest.raises(
        ArtifactContractError,
        match="cannot mix target dataset generations",
    ):
        ModelDatasetCatalog(values)


def test_input_loader_reads_validates_and_releases_dataset_payload(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    config = TargetConfig(horizons=(5,))
    target_reference = _target_reference()
    target_name = TargetNameSchema(config).all_target_columns[0]
    selection_reference = _reference(
        ArtifactStage.FEATURES,
        f"supervised_selection:{target_name}-h5-f0",
        10,
    )
    value = _target_fold_dataset(selection_reference)
    dataset_reference = _reference(
        ArtifactStage.DATASETS,
        f"model_dataset:{target_name}:h5:f0",
        11,
    )

    class DatasetReader:
        def __init__(self) -> None:
            self.paths = paths
            self.calls = 0

        def read(self, reference):
            self.calls += 1
            assert reference == dataset_reference
            return value

    class SelectionReader:
        def __init__(self) -> None:
            self.paths = paths

        def read(self, reference):
            assert reference == selection_reference
            return SimpleNamespace(
                reference=selection_reference,
                target_name=target_name,
                horizon=5,
                fold_id=0,
                target_reference=target_reference,
            )

    dataset_reader = DatasetReader()
    loader = ModelDatasetInputLoader(
        paths,
        dataset_reader=dataset_reader,  # type: ignore[arg-type]
        selection_reader=SelectionReader(),  # type: ignore[arg-type]
        target_config_loader=lambda reference: config,
    )

    catalog = loader.inspect_all({value.key: dataset_reference})

    descriptor = catalog.datasets[value.key]
    assert dataset_reader.calls == 1
    assert descriptor.family is ModelFamily.QUANTILE
    assert descriptor.feature_columns == ("FeatureA",)
    assert descriptor.rows == (3, 2, 2)
    assert not hasattr(descriptor, "dataset")
    assert not hasattr(descriptor, "dataframe")


def test_input_loader_rejects_duplicate_artifact_references() -> None:
    reference = _reference(
        ArtifactStage.DATASETS,
        "model_dataset:Target_MaxReturn:h5:f0",
        20,
    )
    references = {
        ModelDatasetKey("Target_MaxReturn", 5, 0): reference,
        ModelDatasetKey("Target_MaxReturn", 5, 1): reference,
    }

    with pytest.raises(ValueError, match="cannot be duplicated"):
        ModelDatasetInputLoader._references(references)
