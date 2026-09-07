from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.core.artifacts import ArtifactColumn
from src.core.exceptions import ArtifactContractError
from src.refit import ProductionModelKey
from src.inference import ChampionModelBundleLoader
from src.models import ModelFamily


def _loaded_model(family: ModelFamily):
    key = ProductionModelKey(
        family=family,
        target_name=(
            "Target_MaxReturn"
            if family is ModelFamily.QUANTILE
            else "Target_ReturnAtLeast10Pct"
            if family is ModelFamily.CLASSIFICATION
            else "Target_Relevance"
        ),
        horizon=5,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )
    schema = SimpleNamespace(
        feature_columns=("FeatureA", "FeatureB"),
        feature_dtypes=("float64", "float32"),
        data_fingerprint="a" * 64,
    )
    reference = SimpleNamespace(
        key=key,
        feature_schema_fingerprint=schema.data_fingerprint,
    )
    calibrator_fingerprint = "b" * 64
    calibrated = (
        SimpleNamespace(
            adapter=None,
            calibrator=SimpleNamespace(
                model_key_fingerprint=key.data_fingerprint,
                data_fingerprint=calibrator_fingerprint,
            ),
        )
        if family is ModelFamily.CLASSIFICATION
        else None
    )
    loaded = SimpleNamespace(
        reference=reference,
        adapter=SimpleNamespace(model_key=key, feature_columns=schema.feature_columns),
        manifest=SimpleNamespace(
            columns=(
                ArtifactColumn("FeatureA", "float64", True, "feature"),
                ArtifactColumn("FeatureB", "float32", True, "feature"),
            ),
            attributes={"feature_schema_fingerprint": schema.data_fingerprint},
        ),
        report=SimpleNamespace(
            key=key,
            feature_schema_fingerprint=schema.data_fingerprint,
            calibrator_fingerprint=(
                calibrator_fingerprint if family is ModelFamily.CLASSIFICATION else None
            ),
        ),
        calibrated_classifier=calibrated,
    )
    if calibrated is not None:
        calibrated.adapter = loaded.adapter
    return key, schema, reference, loaded


@pytest.mark.parametrize("family", tuple(ModelFamily))
def test_loaded_model_validation_accepts_exact_schema_and_calibration(family) -> None:
    key, schema, reference, loaded = _loaded_model(family)

    ChampionModelBundleLoader._validate_loaded_model(
        key,
        loaded,
        reference,
        schema,
    )


def test_loaded_model_validation_rejects_manifest_dtype_drift() -> None:
    key, schema, reference, loaded = _loaded_model(ModelFamily.QUANTILE)
    loaded.manifest = SimpleNamespace(
        columns=(
            ArtifactColumn("FeatureA", "float32", True, "feature"),
            ArtifactColumn("FeatureB", "float32", True, "feature"),
        )
    )

    with pytest.raises(ArtifactContractError, match="frozen schema differ"):
        ChampionModelBundleLoader._validate_loaded_model(
            key,
            loaded,
            reference,
            schema,
        )


def test_loaded_model_validation_rejects_wrong_calibrator_fingerprint() -> None:
    key, schema, reference, loaded = _loaded_model(ModelFamily.CLASSIFICATION)
    loaded.calibrated_classifier.calibrator.data_fingerprint = "c" * 64

    with pytest.raises(ArtifactContractError, match="calibrator differs"):
        ChampionModelBundleLoader._validate_loaded_model(
            key,
            loaded,
            reference,
            schema,
        )
