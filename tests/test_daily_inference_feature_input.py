from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.features.cross_sectional_artifact import CROSS_SECTIONAL_ARTIFACT_NAME
from src.inference import (
    DailyFeatureInputResolver,
    DailyInferenceConfig,
    DailyInferenceRequest,
    DailyInferenceSchemaValidator,
    FeatureSnapshotReference,
    LoadedInferenceInput,
    PinnedModelBundle,
    ResolvedInferenceInput,
)
from src.refit import (
    FrozenFeatureSchema,
    ProductionModelReference,
    ProductionRefitKey,
)
from src.registry import (
    ChampionReference,
    ModelBundleKey,
    ProductionModelBundleReference,
)


def _digest(value: int) -> str:
    return f"{value:064x}"


def _artifact(
    stage: ArtifactStage,
    name: str,
    value: int,
) -> ArtifactReference:
    manifest_path = (
        f"features/cross_sectional/{value}/manifest.json"
        if stage is ArtifactStage.FEATURES
        and name == CROSS_SECTIONAL_ARTIFACT_NAME
        else f"fixtures/{value}/manifest.json"
    )
    return ArtifactReference(
        artifact_id=_digest(value),
        stage=stage,
        name=name,
        manifest_path=manifest_path,
        manifest_sha256=_digest(value + 1_000),
        schema_version="1",
    )


def _runtime(
    *,
    feature_dtypes: tuple[str, ...] = ("float64", "float64"),
    alternating_order: bool = False,
):
    config = DailyInferenceConfig(horizons=(5,))
    keys = config.expected_model_keys()
    feature_reference = _artifact(
        ArtifactStage.FEATURES,
        CROSS_SECTIONAL_ARTIFACT_NAME,
        1,
    )
    refit_key = ProductionRefitKey(
        as_of_date="2026-09-01",
        feature_artifact_id=feature_reference.artifact_id,
        target_dataset_id=_digest(2),
        configuration_fingerprint=_digest(3),
    )
    selection_reference = _artifact(
        ArtifactStage.FEATURES,
        "supervised_selection:fixture",
        4,
    )
    schemas = tuple(
        FrozenFeatureSchema(
            key=key,
            feature_columns=(
                ("FeatureB", "FeatureA")
                if alternating_order and index % 2
                else ("FeatureA", "FeatureB")
            ),
            feature_dtypes=(
                tuple(reversed(feature_dtypes))
                if alternating_order and index % 2
                else feature_dtypes
            ),
            source_selection_references=(selection_reference,),
            source_fold_ids=(0,),
            configuration_fingerprint=_digest(5),
        )
        for index, key in enumerate(keys)
    )
    references = tuple(
        ProductionModelReference(
            refit_key=refit_key,
            key=key,
            reference=_artifact(
                ArtifactStage.MODELS,
                f"production_model:{key.name}",
                10 + index,
            ),
            training_spec_fingerprint=_digest(30 + index),
            parameter_fingerprint=_digest(40 + index),
            feature_schema_fingerprint=schema.data_fingerprint,
            training_cutoff="2026-09-01",
        )
        for index, (key, schema) in enumerate(zip(keys, schemas, strict=True))
    )
    bundle_key = ModelBundleKey(refit_key=refit_key, required_model_keys=keys)
    bundle_reference = ProductionModelBundleReference(
        key=bundle_key,
        reference=_artifact(
            ArtifactStage.MODELS,
            bundle_key.artifact_name,
            60,
        ),
        bundle_fingerprint=_digest(61),
    )
    champion = ChampionReference(
        bundle_reference=bundle_reference,
        event_reference=_artifact(
            ArtifactStage.MODELS,
            "registry_event:promotion:fixture",
            62,
        ),
        generation=1,
        activated_at_utc=datetime(2026, 9, 1, tzinfo=UTC),
    )
    pinned = PinnedModelBundle(
        champion=champion,
        bundle_reference=bundle_reference,
        model_references=references,
        feature_schemas=schemas,
        configuration_fingerprint=_digest(3),
        code_version="test",
    )
    return (
        config,
        feature_reference,
        SimpleNamespace(
            pinned=pinned,
            expected_keys=keys,
            required_features=("FeatureA", "FeatureB"),
            schemas={schema.key: schema for schema in schemas},
            models={
                schema.key: SimpleNamespace(
                    adapter=SimpleNamespace(
                        model_key=schema.key,
                        feature_columns=schema.feature_columns,
                    )
                )
                for schema in schemas
            },
        ),
    )


def _loaded_input(
    runtime,
    reference: ArtifactReference,
    frame: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...] = ("FeatureA", "FeatureB"),
) -> LoadedInferenceInput:
    frame = frame.loc[:, ["Date", "Symbol", *feature_columns]].copy()
    snapshot = FeatureSnapshotReference(
        feature_reference=reference,
        trading_date=frame["Date"].iloc[0],
        symbols=tuple(frame["Symbol"]),
        feature_columns=feature_columns,
        feature_dtypes=tuple(str(frame[name].dtype) for name in feature_columns),
        feature_data_fingerprint=fingerprint(frame),
    )
    resolved = ResolvedInferenceInput(
        request=DailyInferenceRequest(
            as_of_date=frame["Date"].iloc[0],
            feature_reference=reference,
            symbols=tuple(frame["Symbol"]),
        ),
        bundle=runtime.pinned,
        feature_snapshot=snapshot,
    )
    return LoadedInferenceInput(resolved=resolved, dataframe=frame)


class FeatureReader:
    def __init__(self, reference: ArtifactReference, dataframe: pd.DataFrame):
        self.reference = reference
        self.dataframe = dataframe
        self.latest_calls = 0
        self.read_calls = 0

    def latest(self):
        self.latest_calls += 1
        return self.reference

    def iter_partitions(self, reference, **kwargs):
        self.read_calls += 1
        assert reference == self.reference
        frame = self.dataframe
        symbols = kwargs.get("symbols")
        date_end = kwargs.get("date_end")
        if symbols is not None:
            frame = frame.loc[frame["Symbol"].isin(symbols)]
        if date_end is not None:
            frame = frame.loc[frame["Date"] <= date_end]
        columns = kwargs.get("columns")
        if columns is not None:
            missing = set(columns).difference(frame.columns)
            if missing:
                raise ArtifactContractError(f"Missing fixture columns: {missing}")
            frame = frame.loc[:, list(columns)]
        if not frame.empty:
            yield SimpleNamespace(dataframe=frame.copy(), reference=reference)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(
                [
                    "2026-09-01",
                    "2026-09-01",
                    "2026-09-02",
                    "2026-09-02",
                    "2026-09-03",
                ]
            ),
            "Symbol": ["AAA", "BBB", "AAA", "BBB", "AAA"],
            "FeatureA": [1.0, 2.0, 3.0, 4.0, 5.0],
            "FeatureB": [6.0, 7.0, 8.0, 9.0, 10.0],
        }
    )


def test_resolves_explicit_artifact_and_latest_common_requested_date() -> None:
    config, reference, runtime = _runtime()
    reader = FeatureReader(reference, _frame())
    resolver = DailyFeatureInputResolver(config=config, feature_reader=reader)

    result = resolver.resolve(
        DailyInferenceRequest(
            feature_reference=reference,
            symbols=("BBB", "AAA"),
        ),
        runtime,
    )

    assert reader.latest_calls == 0
    assert reader.read_calls == 1
    assert result.snapshot.feature_reference == reference
    assert result.snapshot.trading_date == pd.Timestamp("2026-09-02")
    assert result.snapshot.symbols == ("AAA", "BBB")
    assert result.snapshot.feature_columns == ("FeatureA", "FeatureB")
    assert result.snapshot.feature_dtypes == ("float64", "float64")
    assert tuple(result.dataframe["Symbol"]) == ("AAA", "BBB")


def test_strict_isolation_rejects_offline_feature_reference(tmp_path) -> None:
    config, offline_reference, runtime = _runtime()
    daily_paths = Paths(project_root=tmp_path).for_daily_inference({})
    reader = FeatureReader(offline_reference, _frame())
    resolver = DailyFeatureInputResolver(
        daily_paths,
        config=config,
        feature_reader=reader,
    )

    with pytest.raises(ArtifactContractError, match="Strict feature isolation"):
        resolver.resolve(
            DailyInferenceRequest(feature_reference=offline_reference),
            runtime,
        )

    assert reader.read_calls == 0


def test_disabled_strict_isolation_allows_explicit_external_reference(
    tmp_path,
) -> None:
    _config, offline_reference, runtime = _runtime()
    config = DailyInferenceConfig(horizons=(5,), strict_feature_isolation=False)
    reader = FeatureReader(offline_reference, _frame())
    resolver = DailyFeatureInputResolver(
        Paths(project_root=tmp_path).for_daily_inference({}),
        config=config,
        feature_reader=reader,
    )

    result = resolver.resolve(
        DailyInferenceRequest(feature_reference=offline_reference),
        runtime,
    )

    assert result.snapshot.feature_reference == offline_reference
    assert reader.read_calls == 1


def test_explicit_artifact_and_as_of_bound_do_not_read_latest() -> None:
    config, reference, runtime = _runtime()
    reader = FeatureReader(reference, _frame())
    resolver = DailyFeatureInputResolver(config=config, feature_reader=reader)

    result = resolver.resolve(
        DailyInferenceRequest(
            as_of_date="2026-09-01",
            feature_reference=reference,
            symbols=("AAA", "BBB"),
        ),
        runtime,
    )

    assert reader.latest_calls == 0
    assert result.snapshot.trading_date == pd.Timestamp("2026-09-01")


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_latest_invalid_date_falls_back_to_prior_complete_date(invalid: float) -> None:
    config, reference, runtime = _runtime()
    config = DailyInferenceConfig(horizons=(5,), missing_value_policy="reject")
    frame = _frame()
    frame = pd.concat(
        [
            frame,
            pd.DataFrame(
                {
                    "Date": [pd.Timestamp("2026-09-03")],
                    "Symbol": ["BBB"],
                    "FeatureA": [invalid],
                    "FeatureB": [11.0],
                }
            ),
        ],
        ignore_index=True,
    )
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, frame),
    )

    result = resolver.resolve(
        DailyInferenceRequest(
            feature_reference=reference,
            symbols=("AAA", "BBB"),
        ),
        runtime,
    )

    assert result.snapshot.trading_date == pd.Timestamp("2026-09-02")


def test_missing_requested_symbol_on_every_date_is_rejected() -> None:
    config, reference, runtime = _runtime()
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, _frame()),
    )

    with pytest.raises(ArtifactContractError, match="No complete valid trading date"):
        resolver.resolve(
            DailyInferenceRequest(
                feature_reference=reference,
                symbols=("AAA", "BBB", "CCC"),
            ),
            runtime,
        )


def test_available_universe_policy_uses_latest_present_requested_subset() -> None:
    _, reference, runtime = _runtime()
    config = DailyInferenceConfig(
        horizons=(5,),
        symbol_completeness_policy="available_universe",
    )
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, _frame()),
    )

    result = resolver.resolve(
        DailyInferenceRequest(
            feature_reference=reference,
            symbols=("AAA", "BBB"),
        ),
        runtime,
    )

    assert result.snapshot.trading_date == pd.Timestamp("2026-09-03")
    assert result.snapshot.symbols == ("AAA",)


def test_feature_resolution_preserves_observed_dtypes_for_later_validation() -> None:
    config, reference, runtime = _runtime()
    frame = _frame().astype({"FeatureA": "float32"})
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, frame),
    )

    result = resolver.resolve(
        DailyInferenceRequest(feature_reference=reference),
        runtime,
    )

    assert result.snapshot.feature_dtypes == ("float32", "float64")


def test_schema_validator_safely_normalizes_to_frozen_dtype() -> None:
    _, reference, runtime = _runtime()
    config = DailyInferenceConfig(
        horizons=(5,),
        feature_dtype_policy="safe_numeric_cast",
    )
    frame = _frame().astype({"FeatureA": "float32", "FeatureB": "float32"})
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, frame),
    )

    resolved = resolver.resolve(
        DailyInferenceRequest(feature_reference=reference),
        runtime,
    )
    result = DailyInferenceSchemaValidator(config).validate(resolved, runtime)

    assert result.snapshot.trading_date == pd.Timestamp("2026-09-03")
    assert tuple(
        str(result.dataframe[name].dtype) for name in runtime.required_features
    ) == (
        "float64",
        "float64",
    )


def test_schema_validator_rejects_exact_dtype_drift() -> None:
    config, reference, runtime = _runtime()
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"]
    loaded = _loaded_input(
        runtime,
        reference,
        frame.astype({"FeatureA": "float32"}),
    )

    with pytest.raises(ArtifactContractError, match="has dtype 'float32'"):
        DailyInferenceSchemaValidator(config).validate(loaded, runtime)


def test_schema_validator_rejects_lossy_numeric_cast() -> None:
    _, reference, runtime = _runtime(feature_dtypes=("float32", "float32"))
    config = DailyInferenceConfig(
        horizons=(5,),
        feature_dtype_policy="safe_numeric_cast",
    )
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"]
    loaded = _loaded_input(runtime, reference, frame)

    with pytest.raises(ArtifactContractError, match="cannot be safely cast"):
        DailyInferenceSchemaValidator(config).validate(loaded, runtime)


def test_schema_validator_preserves_each_models_exact_feature_order() -> None:
    config, reference, runtime = _runtime(alternating_order=True)
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"]
    loaded = _loaded_input(runtime, reference, frame)

    validated = DailyInferenceSchemaValidator(config).validate(loaded, runtime)

    observed = {
        tuple(validated.for_model(key).columns) for key in runtime.expected_keys
    }
    assert observed == {("FeatureA", "FeatureB"), ("FeatureB", "FeatureA")}


def test_schema_validator_rejects_adapter_schema_drift() -> None:
    config, reference, runtime = _runtime()
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"]
    loaded = _loaded_input(runtime, reference, frame)
    key = runtime.expected_keys[0]
    runtime.models[key].adapter.feature_columns = ("FeatureB", "FeatureA")

    with pytest.raises(ArtifactContractError, match="adapter schema differs"):
        DailyInferenceSchemaValidator(config).validate(loaded, runtime)


@pytest.mark.parametrize(
    ("invalid", "message"),
    [(np.nan, "Missing production"), (np.inf, "Infinite production")],
)
def test_schema_validator_rejects_disallowed_feature_values(
    invalid: float,
    message: str,
) -> None:
    _, reference, runtime = _runtime()
    config = DailyInferenceConfig(horizons=(5,), missing_value_policy="reject")
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"].copy()
    frame.loc[frame.index[0], "FeatureA"] = invalid
    loaded = _loaded_input(runtime, reference, frame)

    with pytest.raises(ArtifactContractError, match=message):
        DailyInferenceSchemaValidator(config).validate(loaded, runtime)


def test_schema_validator_allows_missing_values_when_configured() -> None:
    config, reference, runtime = _runtime()
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"].copy()
    frame.loc[frame.index[0], "FeatureA"] = np.nan
    loaded = _loaded_input(runtime, reference, frame)

    validated = DailyInferenceSchemaValidator(config).validate(loaded, runtime)

    assert validated.for_model(runtime.expected_keys[0])["FeatureA"].isna().sum() == 1


@pytest.mark.parametrize(
    "feature_columns",
    [("FeatureB", "FeatureA"), ("FeatureA", "FeatureB", "Extra")],
)
def test_schema_validator_rejects_reordered_or_extra_union_columns(
    feature_columns: tuple[str, ...],
) -> None:
    config, reference, runtime = _runtime()
    frame = _frame().loc[lambda value: value["Date"] == "2026-09-02"].copy()
    frame["Extra"] = 1.0
    loaded = _loaded_input(
        runtime,
        reference,
        frame,
        feature_columns=feature_columns,
    )

    with pytest.raises(ArtifactContractError, match="reordered union columns"):
        DailyInferenceSchemaValidator(config).validate(loaded, runtime)


def test_duplicate_date_symbol_observations_are_rejected() -> None:
    config, reference, runtime = _runtime()
    frame = pd.concat([_frame(), _frame().iloc[[0]]], ignore_index=True)
    resolver = DailyFeatureInputResolver(
        config=config,
        feature_reader=FeatureReader(reference, frame),
    )

    with pytest.raises(ArtifactContractError, match="duplicate Date/Symbol"):
        resolver.resolve(
            DailyInferenceRequest(feature_reference=reference),
            runtime,
        )
