"""Focused tests for mature production-refit observation construction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    HIGH,
    LOW,
    OPEN,
    SYMBOL_COLUMN,
    TARGET_RELEVANCE,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import DataValidationError
from src.core.provenance import configuration_fingerprint
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelKey,
    ProductionObservationSet,
    ProductionRefitConfig,
    ProductionRefitKey,
    ProductionRefitObservationBuilder,
)
from src.features import FeatureProjection, FeatureSet
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.models import ModelFamily
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetGenerator,
    UniverseTargetAssembler,
)


def _artifact(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = marker * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference(marker: str = "b") -> TargetDatasetReference:
    digest = marker * 64
    return TargetDatasetReference(
        dataset_id=digest,
        dataset_name="canonical-targets",
        manifest_path=f"targets/canonical-targets/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
        data_fingerprint=digest,
    )


def _price_frame(offset: float = 0.0) -> pd.DataFrame:
    close = np.linspace(100.0 + offset, 114.0 + offset, 15)
    return pd.DataFrame(
        {
            OPEN: close - 0.5,
            HIGH: close + 2.0,
            LOW: close - 2.0,
            CLOSE: close,
        },
        index=pd.date_range("2024-01-01", periods=len(close), name=DATE_COLUMN),
    )


def _fixture():
    target_config = TargetConfig(horizons=(2,), relevance_grade_count=8)
    config = ProductionRefitConfig.from_target_config(
        target_config,
        recency_decay_lambda=0.05,
    )
    targets = UniverseTargetAssembler(target_config).assemble(
        {
            "A": TargetGenerator(target_config).generate(_price_frame(), symbol="A"),
            "B": TargetGenerator(target_config).generate(
                _price_frame(10.0), symbol="B"
            ),
        }
    )
    frames: list[pd.DataFrame] = []
    for symbol_index, symbol in enumerate(("A", "B")):
        dates = pd.date_range("2024-01-01", periods=15, name=DATE_COLUMN)
        frames.append(
            pd.DataFrame(
                {
                    DATE_COLUMN: dates,
                    SYMBOL_COLUMN: symbol,
                    "FeatureA": np.arange(15, dtype=float) + symbol_index,
                    "FeatureB": np.linspace(0.0, 1.0, 15),
                    "UnusedFeature": 7.0,
                }
            )
        )
    features = FeatureSet(
        pd.concat(frames, ignore_index=True).sort_values(
            [DATE_COLUMN, SYMBOL_COLUMN], kind="stable", ignore_index=True
        )
    )
    features.add_feature_group(
        "fixture",
        ["FeatureA", "FeatureB", "UnusedFeature"],
        owner_name="Fixture",
    )
    feature_reference = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        "a",
    )
    target_reference = _target_reference()
    refit_key = ProductionRefitKey(
        as_of_date="2024-01-10",
        feature_artifact_id=feature_reference.artifact_id,
        target_dataset_id=target_reference.dataset_id,
        configuration_fingerprint=configuration_fingerprint(config),
    )
    return config, features, targets, feature_reference, target_reference, refit_key


def _key(config: ProductionRefitConfig, family: ModelFamily) -> ProductionModelKey:
    return next(key for key in config.expected_model_keys() if key.family is family)


def _schema(key: ProductionModelKey, columns: tuple[str, ...]) -> FrozenFeatureSchema:
    return FrozenFeatureSchema(
        key=key,
        feature_columns=columns,
        feature_dtypes=tuple("float64" for _ in columns),
        source_selection_references=(
            _artifact(ArtifactStage.FEATURES, "supervised_selection:fold-0", "1"),
            _artifact(ArtifactStage.FEATURES, "supervised_selection:fold-1", "2"),
        ),
        source_fold_ids=(0, 1),
        configuration_fingerprint="c" * 64,
    )


class _FeatureReader:
    def __init__(self, value: FeatureSet) -> None:
        self.value = value
        self.references: list[ArtifactReference] = []

    def read(self, reference: ArtifactReference | None = None) -> FeatureSet:
        assert reference is not None
        self.references.append(reference)
        return self.value


class _ProjectingFeatureReader(_FeatureReader):
    def __init__(self, value: FeatureSet) -> None:
        super().__init__(value)
        self.projections: list[FeatureProjection] = []

    def read_projected(self, request: FeatureProjection) -> pd.DataFrame:
        self.references.append(request.reference)
        self.projections.append(request)
        columns = request.columns or tuple(self.value.feature_columns)
        return self.value.dataframe.loc[
            :, [DATE_COLUMN, SYMBOL_COLUMN, *columns]
        ].copy(deep=True)


class _TargetReader:
    def __init__(self, value) -> None:
        self.value = value
        self.references: list[TargetDatasetReference] = []

    def read_reference(self, reference: TargetDatasetReference):
        self.references.append(reference)
        return self.value


def _builder(fixture):
    config, features, targets, *_ = fixture
    feature_reader = _FeatureReader(features)
    target_reader = _TargetReader(targets)
    builder = ProductionRefitObservationBuilder(
        config,
        feature_reader=feature_reader,
        target_reader=target_reader,
    )
    return builder, feature_reader, target_reader


def test_build_all_reads_explicit_artifacts_once_and_materializes_frozen_columns() -> (
    None
):
    fixture = _fixture()
    config, _, _, feature_reference, target_reference, refit_key = fixture
    quantile = _key(config, ModelFamily.QUANTILE)
    classifier = _key(config, ModelFamily.CLASSIFICATION)
    ranking = _key(config, ModelFamily.RANKING)
    schemas = (
        _schema(quantile, ("FeatureB", "FeatureA")),
        _schema(classifier, ("FeatureA",)),
        _schema(ranking, ("FeatureB",)),
    )
    builder, feature_reader, target_reader = _builder(fixture)

    result = builder.build_all(
        refit_key=refit_key,
        feature_schemas=schemas,
        feature_reference=feature_reference,
        target_reference=target_reference,
    )

    assert feature_reader.references == [feature_reference]
    assert target_reader.references == [target_reference]
    assert len(result.observations) == 3
    assert len(result.data_fingerprint) == 64
    for schema in schemas:
        value = result.for_key(schema.key)
        assert isinstance(value, ProductionObservationSet)
        assert tuple(value.X.columns) == schema.feature_columns
        assert "UnusedFeature" not in value.X
        assert (value.dates <= refit_key.as_of_date).all()
        assert (value.label_end_dates <= refit_key.as_of_date).all()
        assert value.training_cutoff == value.dates.max()
        assert value.sample_weight.max() == pytest.approx(1.0)
        ages = (value.training_cutoff - value.dates).dt.days.to_numpy()
        np.testing.assert_allclose(value.sample_weight, np.exp(-0.05 * ages))
    assert result.for_key(ranking).model_target_name == TARGET_RELEVANCE_GRADE
    assert result.for_key(ranking).ranking_group is not None
    assert result.for_key(quantile).model_target_name == quantile.target_name
    assert result.for_key(quantile).ranking_group is None
    classifier_frame = result.for_key(classifier).classifier_frame()
    assert classifier_frame["LabelAvailable"].all()
    assert classifier.target_name in classifier_frame
    assert (
        tuple(classifier_frame.loc[:, schemas[1].feature_columns].columns)
        == schemas[1].feature_columns
    )
    assert "sample_weight" in classifier_frame
    classifier_frame.loc[:, "FeatureA"] = -999.0
    assert not result.for_key(classifier).X["FeatureA"].eq(-999.0).any()


def test_build_all_projects_only_union_of_frozen_production_features() -> None:
    fixture = _fixture()
    config, features, targets, feature_reference, target_reference, refit_key = fixture
    quantile = _key(config, ModelFamily.QUANTILE)
    classifier = _key(config, ModelFamily.CLASSIFICATION)
    reader = _ProjectingFeatureReader(features)
    builder = ProductionRefitObservationBuilder(
        config,
        feature_reader=reader,
        target_reader=_TargetReader(targets),
    )

    result = builder.build_all(
        refit_key=refit_key,
        feature_schemas=(
            _schema(quantile, ("FeatureB", "FeatureA")),
            _schema(classifier, ("FeatureA",)),
        ),
        feature_reference=feature_reference,
        target_reference=target_reference,
    )

    assert len(result.observations) == 2
    assert reader.references == [feature_reference]
    assert len(reader.projections) == 1
    assert reader.projections[0].columns == ("FeatureA", "FeatureB")
    assert "UnusedFeature" not in reader.projections[0].columns


def test_as_of_filter_excludes_future_signals_and_labels_not_yet_known() -> None:
    fixture = _fixture()
    config, _, targets, feature_reference, target_reference, refit_key = fixture
    key = _key(config, ModelFamily.QUANTILE)
    builder, _, _ = _builder(fixture)

    result = builder.build_all(
        refit_key=refit_key,
        feature_schemas=(_schema(key, ("FeatureA",)),),
        feature_reference=feature_reference,
        target_reference=target_reference,
    )
    value = result.observations[0]
    report = result.reports[0]
    horizon = targets.dataframe.loc[targets.dataframe["Horizon"] == key.horizon]
    expected = horizon.loc[
        horizon["LabelAvailable"]
        & (horizon[DATE_COLUMN] <= refit_key.as_of_date)
        & (horizon["LabelEndDate"] <= refit_key.as_of_date)
    ]

    assert len(value) == len(expected)
    assert report.mature_rows == len(expected)
    assert report.after_as_of_rows > 0
    assert report.not_yet_mature_rows > 0
    assert (
        sum(
            (
                report.after_as_of_rows,
                report.unavailable_rows,
                report.not_yet_mature_rows,
                report.mature_rows,
            )
        )
        == report.input_rows
    )


def test_observation_build_is_deterministic_for_schema_input_order() -> None:
    fixture = _fixture()
    config, _, _, feature_reference, target_reference, refit_key = fixture
    left_schema = _schema(_key(config, ModelFamily.QUANTILE), ("FeatureA",))
    right_schema = _schema(_key(config, ModelFamily.RANKING), ("FeatureB",))
    builder, _, _ = _builder(fixture)

    left = builder.build_all(
        refit_key=refit_key,
        feature_schemas=(left_schema, right_schema),
        feature_reference=feature_reference,
        target_reference=target_reference,
    )
    right = builder.build_all(
        refit_key=refit_key,
        feature_schemas=(right_schema, left_schema),
        feature_reference=feature_reference,
        target_reference=target_reference,
    )

    assert left.data_fingerprint == right.data_fingerprint
    for key in (left_schema.key, right_schema.key):
        pdt.assert_frame_equal(left.for_key(key).X, right.for_key(key).X)
        pdt.assert_series_equal(left.for_key(key).y, right.for_key(key).y)


def test_request_rejects_implicit_or_disconnected_lineage() -> None:
    fixture = _fixture()
    config, _, _, feature_reference, target_reference, refit_key = fixture
    schema = _schema(_key(config, ModelFamily.QUANTILE), ("FeatureA",))
    builder, _, _ = _builder(fixture)

    wrong_feature = replace(feature_reference, artifact_id="d" * 64)
    with pytest.raises(ValueError, match="canonical cross-sectional"):
        builder.build_all(
            refit_key=refit_key,
            feature_schemas=(schema,),
            feature_reference=wrong_feature,
            target_reference=target_reference,
        )
    wrong_target = replace(target_reference, dataset_id="e" * 64)
    with pytest.raises(ValueError, match="canonical target"):
        builder.build_all(
            refit_key=refit_key,
            feature_schemas=(schema,),
            feature_reference=feature_reference,
            target_reference=wrong_target,
        )
    wrong_target_schema = replace(target_reference, schema_version="2")
    with pytest.raises(ValueError, match="configured target schema"):
        builder.build_all(
            refit_key=refit_key,
            feature_schemas=(schema,),
            feature_reference=feature_reference,
            target_reference=wrong_target_schema,
        )
    wrong_refit = replace(refit_key, configuration_fingerprint="f" * 64)
    with pytest.raises(ValueError, match="configuration fingerprint"):
        builder.build_all(
            refit_key=wrong_refit,
            feature_schemas=(schema,),
            feature_reference=feature_reference,
            target_reference=target_reference,
        )


def test_missing_frozen_feature_and_duplicate_source_identity_are_rejected() -> None:
    fixture = _fixture()
    config, features, _, feature_reference, target_reference, refit_key = fixture
    key = _key(config, ModelFamily.QUANTILE)
    builder, _, _ = _builder(fixture)
    with pytest.raises(DataValidationError, match="absent"):
        builder.build_all(
            refit_key=refit_key,
            feature_schemas=(_schema(key, ("MissingFeature",)),),
            feature_reference=feature_reference,
            target_reference=target_reference,
        )

    duplicated = FeatureSet(
        pd.concat([features.dataframe, features.dataframe.iloc[[0]]], ignore_index=True)
    )
    duplicated.add_feature_group(
        "fixture",
        ["FeatureA", "FeatureB", "UnusedFeature"],
        owner_name="Fixture",
    )
    duplicate_reader = _FeatureReader(duplicated)
    target_reader = _TargetReader(fixture[2])
    duplicate_builder = ProductionRefitObservationBuilder(
        config,
        feature_reader=duplicate_reader,
        target_reader=target_reader,
    )
    with pytest.raises(DataValidationError, match="unique by Date and Symbol"):
        duplicate_builder.build_all(
            refit_key=refit_key,
            feature_schemas=(_schema(key, ("FeatureA",)),),
            feature_reference=feature_reference,
            target_reference=target_reference,
        )


def test_target_config_and_model_target_contracts_are_enforced() -> None:
    fixture = _fixture()
    config, _, targets, feature_reference, target_reference, refit_key = fixture
    key = _key(config, ModelFamily.QUANTILE)
    schema = _schema(key, ("FeatureA",))
    mismatched = ProductionRefitConfig.from_target_config(
        TargetConfig(horizons=(2,), relevance_grade_count=16)
    )
    builder = ProductionRefitObservationBuilder(
        mismatched,
        feature_reader=_FeatureReader(fixture[1]),
        target_reader=_TargetReader(targets),
    )
    mismatched_refit = replace(
        refit_key,
        configuration_fingerprint=configuration_fingerprint(mismatched),
    )
    with pytest.raises(DataValidationError, match="target configuration"):
        builder.build_all(
            refit_key=mismatched_refit,
            feature_schemas=(
                _schema(_key(mismatched, ModelFamily.QUANTILE), ("FeatureA",)),
            ),
            feature_reference=feature_reference,
            target_reference=target_reference,
        )

    value_builder, _, _ = _builder(fixture)
    value = value_builder.build(
        refit_key=refit_key,
        feature_schema=schema,
        feature_reference=feature_reference,
        target_reference=target_reference,
    )
    with pytest.raises(DataValidationError, match="numeric target"):
        replace(value, y=value.y.rename(TARGET_RELEVANCE))
    with pytest.raises(DataValidationError, match="dtype differs"):
        replace(value, X=value.X.astype("float32"))
    assert value.y.name == key.target_name
