from __future__ import annotations

from dataclasses import fields

import pandas as pd
import pytest

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.refit import ProductionModelKey
from src.inference import (
    AssembledForecastResult,
    DailyInferenceRequest,
    FamilyPredictionResult,
    FeatureSnapshotReference,
)
from src.models import ModelFamily


def _reference(stage: ArtifactStage, marker: str) -> ArtifactReference:
    digest = (marker * 64)[:64]
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=f"test-{stage.value}",
        manifest_path=f"test/{marker}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def test_request_requires_explicit_feature_reference_and_is_deterministic() -> None:
    reference = _reference(ArtifactStage.FEATURES, "a")
    replay = DailyInferenceRequest(
        "2026-09-05",
        reference,
        ("BBB", "AAA"),
    )

    with pytest.raises(ValueError, match="feature_reference"):
        DailyInferenceRequest(symbols=("BBB", "AAA"))
    assert replay.feature_reference == reference
    assert replay.symbols == ("AAA", "BBB")
    assert replay.inference_date == pd.Timestamp("2026-09-05")
    assert (
        replay.data_fingerprint
        == DailyInferenceRequest(
            "2026-09-05",
            _reference(ArtifactStage.FEATURES, "a"),
            ("AAA", "BBB"),
        ).data_fingerprint
    )


def test_feature_snapshot_is_lightweight_and_schema_aligned() -> None:
    snapshot = FeatureSnapshotReference(
        feature_reference=_reference(ArtifactStage.FEATURES, "b"),
        trading_date="2026-09-04",
        symbols=("BBB", "AAA"),
        feature_columns=("FeatureA", "FeatureB"),
        feature_dtypes=("float64", "float32"),
        feature_data_fingerprint="c" * 64,
    )

    assert snapshot.symbols == ("AAA", "BBB")
    assert snapshot.row_count == 2
    assert snapshot.feature_dtypes == ("float64", "float32")
    assert (
        snapshot.data_fingerprint
        == FeatureSnapshotReference(
            feature_reference=snapshot.feature_reference,
            trading_date=snapshot.trading_date,
            symbols=("AAA", "BBB"),
            feature_columns=snapshot.feature_columns,
            feature_dtypes=snapshot.feature_dtypes,
            feature_data_fingerprint=snapshot.feature_data_fingerprint,
        ).data_fingerprint
    )
    assert not any(field.name in {"frame", "dataframe"} for field in fields(snapshot))

    with pytest.raises(ValueError, match="align"):
        FeatureSnapshotReference(
            feature_reference=snapshot.feature_reference,
            trading_date=snapshot.trading_date,
            symbols=snapshot.symbols,
            feature_columns=snapshot.feature_columns,
            feature_dtypes=("float64",),
            feature_data_fingerprint=snapshot.feature_data_fingerprint,
        )


def test_family_prediction_result_retains_only_summary_identity() -> None:
    key = ProductionModelKey(
        family=ModelFamily.QUANTILE,
        target_name="Target_MaxReturn",
        horizon=5,
        quantiles=(0.1, 0.5, 0.9),
    )
    result = FamilyPredictionResult(
        family=ModelFamily.QUANTILE,
        trading_date="2026-09-04",
        model_keys=(key,),
        output_columns=("MaximumReturnRawQ10", "MaximumReturnQ10"),
        row_count=600,
        prediction_data_fingerprint=fingerprint({"synthetic": "predictions"}),
    )

    assert result.row_count == 600
    assert result.model_keys == (key,)
    assert not any(field.name in {"frame", "dataframe"} for field in fields(result))

    with pytest.raises(ArtifactContractError, match="prediction family"):
        FamilyPredictionResult(
            family=ModelFamily.CLASSIFICATION,
            trading_date=result.trading_date,
            model_keys=(key,),
            output_columns=result.output_columns,
            row_count=result.row_count,
            prediction_data_fingerprint=result.prediction_data_fingerprint,
        )


def test_assembled_forecast_summary_requires_all_families_and_wide_rows() -> None:
    keys = {
        ModelFamily.QUANTILE: tuple(
            ProductionModelKey(
                family=ModelFamily.QUANTILE,
                target_name="Target_MaxReturn",
                horizon=horizon,
                quantiles=(0.1, 0.5, 0.9),
            )
            for horizon in (5, 10)
        ),
        ModelFamily.CLASSIFICATION: tuple(
            ProductionModelKey(
                family=ModelFamily.CLASSIFICATION,
                target_name="Target_ReturnAtLeast10Pct",
                horizon=horizon,
            )
            for horizon in (5, 10)
        ),
        ModelFamily.RANKING: tuple(
            ProductionModelKey(
                family=ModelFamily.RANKING,
                target_name="Target_Relevance",
                horizon=horizon,
            )
            for horizon in (5, 10)
        ),
    }
    families = tuple(
        FamilyPredictionResult(
            family=family,
            trading_date="2026-09-04",
            model_keys=model_keys,
            output_columns=(f"{family.value}_output",),
            row_count=4,
            prediction_data_fingerprint=fingerprint(family.value),
        )
        for family, model_keys in keys.items()
    )
    result = AssembledForecastResult(
        trading_date="2026-09-04",
        horizons=(5, 10),
        family_results=families,
        output_columns=("Date", "Symbol", "Horizon", "ExpectedReturn"),
        symbol_count=2,
        row_count=4,
        forecast_data_fingerprint=fingerprint("wide-forecast"),
    )

    assert result.row_count == 4
    assert {value.family for value in result.family_results} == set(ModelFamily)
    assert not any(field.name in {"frame", "dataframe"} for field in fields(result))

    with pytest.raises(ArtifactContractError, match="symbol_count"):
        AssembledForecastResult(
            trading_date=result.trading_date,
            horizons=result.horizons,
            family_results=result.family_results,
            output_columns=result.output_columns,
            symbol_count=3,
            row_count=result.row_count,
            forecast_data_fingerprint=result.forecast_data_fingerprint,
        )
