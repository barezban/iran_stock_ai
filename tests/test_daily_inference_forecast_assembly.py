from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from config.constants import (
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import (
    ClassifierPredictionBatch,
    DailyForecastAssembler,
    DailyInferenceConfig,
    FamilyPredictionResult,
    QuantilePredictionBatch,
    RankingPredictionBatch,
)
from src.models import ModelFamily


DATE = pd.Timestamp("2026-09-05")
SYMBOLS = ("AAA", "BBB")


def _artifact(stage: ArtifactStage, digit: str) -> ArtifactReference:
    digest = digit * 64
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=f"test-{stage.value}",
        manifest_path=f"test/{digit}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _fixture(target_schema_version: str = "1"):
    config = DailyInferenceConfig(
        horizons=(5,),
        risk_score_epsilon=0.01,
        target_schema_version=target_schema_version,
    )
    keys = config.expected_model_keys()
    models = {}
    schemas = {}
    model_references = []
    feature_schemas = []
    for index, key in enumerate(keys, start=1):
        model_reference = SimpleNamespace(
            key=key,
            reference=SimpleNamespace(artifact_id=f"{index:064x}"),
        )
        models[key] = SimpleNamespace(
            reference=model_reference,
        )
        schema = SimpleNamespace(
            key=key,
            data_fingerprint=f"{index + 20:064x}",
        )
        schemas[key] = schema
        model_references.append(model_reference)
        feature_schemas.append(schema)
    bundle = SimpleNamespace(
        expected_keys=keys,
        models=models,
        schemas=schemas,
        pinned=SimpleNamespace(
            bundle_id="a" * 64,
            generation=7,
            event_id="b" * 64,
            horizons=(5,),
        ),
    )
    feature_reference = _artifact(ArtifactStage.FEATURES, "c")
    features = SimpleNamespace(
        dataframe=pd.DataFrame(
            {
                "Date": [DATE, DATE],
                "Symbol": list(SYMBOLS),
                "FeatureA": [1.0, 2.0],
            }
        ),
        snapshot=SimpleNamespace(
            trading_date=DATE,
            symbols=SYMBOLS,
            feature_reference=feature_reference,
            feature_data_fingerprint="d" * 64,
        ),
    )
    lineage = SimpleNamespace(
        bundle=SimpleNamespace(
            model_keys=keys,
            model_references=tuple(model_references),
            feature_schemas=tuple(feature_schemas),
            bundle_id="a" * 64,
            generation=7,
            event_id="b" * 64,
            horizons=(5,),
        ),
        feature_snapshot=features.snapshot,
    )

    quantile_parts = []
    corrected = {
        TARGET_MAX_RETURN: ([0.30, 0.01], [0.40, 0.02], [0.70, 0.05]),
        TARGET_MAX_DRAWDOWN: ([0.01, 0.02], [0.03, 0.04], [0.05, 0.06]),
        TARGET_PRE_PEAK_DRAWDOWN: (
            [0.01, 0.02],
            [0.03, 0.04],
            [0.05, 0.06],
        ),
        TARGET_MAX_ADVERSE_EXCURSION: (
            [0.08, 0.09],
            [0.12, 0.13],
            [0.18, 0.19],
        ),
        TARGET_TIME_TO_PEAK: ([1.0, 2.0], [3.0, 4.0], [5.0, 6.0]),
    }
    for key in keys:
        if key.family is not ModelFamily.QUANTILE:
            continue
        q10, q50, q90 = corrected[key.target_name]
        quantile_parts.append(
            pd.DataFrame(
                {
                    "Date": [DATE, DATE],
                    "Symbol": list(SYMBOLS),
                    "Horizon": key.horizon,
                    "Target": key.target_name,
                    "ModelFamily": key.family.value,
                    "ChampionBundleId": "a" * 64,
                    "ChampionGeneration": 7,
                    "ModelArtifactId": models[key].reference.reference.artifact_id,
                    "RawQ10": [0.90, 0.11],
                    "Q10": q10,
                    "RawQ50": [0.80, 0.12],
                    "Q50": q50,
                    "RawQ90": [0.70, 0.13],
                    "Q90": q90,
                    "QuantileCrossingCorrected": [True, False],
                }
            )
        )
    quantile_frame = pd.concat(quantile_parts, ignore_index=True)

    classifier_parts = []
    for key in keys:
        if key.family is not ModelFamily.CLASSIFICATION:
            continue
        classifier_parts.append(
            pd.DataFrame(
                {
                    "Date": [DATE, DATE],
                    "Symbol": list(SYMBOLS),
                    "Horizon": key.horizon,
                    "Target": key.target_name,
                    "ModelFamily": key.family.value,
                    "ChampionBundleId": "a" * 64,
                    "ChampionGeneration": 7,
                    "ModelArtifactId": models[key].reference.reference.artifact_id,
                    "RawProbability": [0.25, 0.75],
                    "CalibratedProbability": [0.30, 0.70],
                }
            )
        )
    classifier_frame = pd.concat(classifier_parts, ignore_index=True)
    ranking_key = next(key for key in keys if key.family is ModelFamily.RANKING)
    ranking_frame = pd.DataFrame(
        {
            "Date": [DATE, DATE],
            "Symbol": list(SYMBOLS),
            "Horizon": ranking_key.horizon,
            "Target": TARGET_RELEVANCE,
            "ModelFamily": ModelFamily.RANKING.value,
            "ChampionBundleId": "a" * 64,
            "ChampionGeneration": 7,
            "ModelArtifactId": models[ranking_key].reference.reference.artifact_id,
            "RankingScore": [99.0, -5.0],
            "DailyRank": pd.Series([1, 2], dtype="int64"),
        }
    )

    def batch(family, frame, batch_type):
        family_keys = tuple(key for key in keys if key.family is family)
        summary = FamilyPredictionResult(
            family=family,
            trading_date=DATE,
            model_keys=family_keys,
            output_columns=tuple(frame.columns),
            row_count=len(frame),
            prediction_data_fingerprint=fingerprint(frame),
        )
        return batch_type(summary=summary, dataframe=frame)

    return (
        config,
        bundle,
        lineage,
        batch(ModelFamily.QUANTILE, quantile_frame, QuantilePredictionBatch),
        batch(
            ModelFamily.CLASSIFICATION,
            classifier_frame,
            ClassifierPredictionBatch,
        ),
        batch(ModelFamily.RANKING, ranking_frame, RankingPredictionBatch),
    )


def test_forecast_assembly_is_wide_complete_and_uses_corrected_mr_quantiles() -> None:
    config, bundle, lineage, quantiles, classifiers, ranking = _fixture()

    result = DailyForecastAssembler(config).assemble(
        quantiles=quantiles,
        classifiers=classifiers,
        ranking=ranking,
        lineage=lineage,
    )

    frame = result.dataframe.set_index("Symbol")
    assert tuple(result.dataframe.columns) == config.output.columns
    assert result.summary.row_count == 2
    assert result.summary.symbol_count == 2
    assert result.summary.forecast_data_fingerprint == fingerprint(result.dataframe)
    assert frame.loc["AAA", "MaximumReturnRawQ50"] == pytest.approx(0.80)
    assert frame.loc["AAA", "ExpectedReturn"] == pytest.approx(0.40)
    assert frame.loc["AAA", "UpsidePotential"] == pytest.approx(0.30)
    assert frame.loc["AAA", "DownsideRisk"] == pytest.approx(0.10)
    assert frame.loc["AAA", "Uncertainty"] == pytest.approx(0.40)
    assert frame.loc["AAA", "SkewnessProxy"] == pytest.approx(0.20)
    assert frame.loc["AAA", "RiskAdjustedForecastScore"] == pytest.approx(0.40 / 0.41)
    assert frame.loc["AAA", "RankingScore"] == pytest.approx(99.0)
    assert (
        frame.loc["AAA", "RiskAdjustedForecastScore"]
        != frame.loc["AAA", "RankingScore"]
    )
    assert frame.loc["AAA", "ReturnAtLeast10PctRawProbability"] == 0.25
    assert frame.loc["AAA", "ReturnAtLeast10PctCalibratedProbability"] == 0.30
    assert frame.loc["AAA", "DrawdownAtMost5PctRawProbability"] == 0.25
    assert frame.loc["AAA", "DrawdownAtMost5PctCalibratedProbability"] == 0.30
    assert set(result.dataframe["FeatureArtifactId"]) == {"c" * 64}
    assert set(result.dataframe["FeatureDataFingerprint"]) == {"d" * 64}
    assert set(result.dataframe["ChampionEventId"]) == {"b" * 64}

    return_key = next(
        key
        for key in config.expected_model_keys()
        if key.target_name == TARGET_MAX_RETURN
    )
    assert set(result.dataframe["MaximumReturnModelArtifactId"]) == {
        bundle.models[return_key].reference.reference.artifact_id
    }
    assert set(result.dataframe["MaximumReturnFeatureSchemaFingerprint"]) == {
        bundle.schemas[return_key].data_fingerprint
    }


def test_schema_v2_forecast_assembly_preserves_both_downside_routes() -> None:
    config, _, lineage, quantiles, classifiers, ranking = _fixture("2")

    result = DailyForecastAssembler(config).assemble(
        quantiles=quantiles,
        classifiers=classifiers,
        ranking=ranking,
        lineage=lineage,
    )

    frame = result.dataframe.set_index("Symbol")
    assert tuple(result.dataframe.columns) == config.output.columns
    assert frame.loc["AAA", "PrePeakDrawdownQ50"] == pytest.approx(0.03)
    assert frame.loc["AAA", "MaximumAdverseExcursionQ50"] == pytest.approx(0.12)
    assert (
        frame.loc[
            "AAA",
            "MaxAdverseExcursionAtMost5PctCalibratedProbability",
        ]
        == pytest.approx(0.30)
    )
    assert "PrePeakDrawdownModelArtifactId" in frame.columns
    assert "MaximumAdverseExcursionModelArtifactId" in frame.columns
    assert "MaxAdverseExcursionClassifierModelArtifactId" in frame.columns
    assert "MaximumDrawdownQ50" not in frame.columns
    assert "DrawdownAtMost5PctRawProbability" not in frame.columns


def test_forecast_assembly_rejects_missing_model_rows() -> None:
    config, _, lineage, quantiles, classifiers, ranking = _fixture()
    shortened = quantiles.dataframe.iloc[:-1].reset_index(drop=True)
    quantiles = QuantilePredictionBatch(
        summary=FamilyPredictionResult(
            family=ModelFamily.QUANTILE,
            trading_date=DATE,
            model_keys=quantiles.summary.model_keys,
            output_columns=tuple(shortened.columns),
            row_count=len(shortened),
            prediction_data_fingerprint=fingerprint(shortened),
        ),
        dataframe=shortened,
    )

    with pytest.raises(ArtifactContractError, match="coverage is incomplete"):
        DailyForecastAssembler(config).assemble(
            quantiles=quantiles,
            classifiers=classifiers,
            ranking=ranking,
            lineage=lineage,
        )


def test_forecast_assembly_rejects_model_lineage_mismatch() -> None:
    config, _, lineage, quantiles, classifiers, ranking = _fixture()
    ranking_frame = ranking.dataframe.assign(ModelArtifactId="0" * 64)
    ranking = RankingPredictionBatch(
        summary=FamilyPredictionResult(
            family=ModelFamily.RANKING,
            trading_date=DATE,
            model_keys=ranking.summary.model_keys,
            output_columns=tuple(ranking_frame.columns),
            row_count=len(ranking_frame),
            prediction_data_fingerprint=fingerprint(ranking_frame),
        ),
        dataframe=ranking_frame,
    )

    with pytest.raises(ArtifactContractError, match="lineage differs"):
        DailyForecastAssembler(config).assemble(
            quantiles=quantiles,
            classifiers=classifiers,
            ranking=ranking,
            lineage=lineage,
        )


def test_forecast_assembly_rejects_mutated_family_batch() -> None:
    config, _, lineage, quantiles, classifiers, ranking = _fixture()
    classifiers.dataframe.loc[0, "RawProbability"] = 0.99

    with pytest.raises(ArtifactContractError, match="incomplete or changed"):
        DailyForecastAssembler(config).assemble(
            quantiles=quantiles,
            classifiers=classifiers,
            ranking=ranking,
            lineage=lineage,
        )
