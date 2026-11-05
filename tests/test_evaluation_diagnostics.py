"""Focused tests for temporal, regime, sector, and cross-sectional diagnostics."""

from __future__ import annotations

from hashlib import sha256
from types import SimpleNamespace

import pandas as pd
import pytest

from config.constants import TARGET_MAX_RETURN, TARGET_RELEVANCE
from config.paths import Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.evaluation import (
    DiagnosticContextFrame,
    DiagnosticContextLoader,
    DiagnosticDimension,
    DiagnosticsEvaluationConfig,
    EvaluationConfig,
    EvaluationDiagnosticsEvaluator,
    EvaluationKey,
    PredictionLabelAligner,
    RankingEvaluationConfig,
)
from src.models import ModelFamily, ModelKey, ModelPredictionSet, ModelStage
from src.models.predictions import (
    IDENTITY_COLUMNS,
    PredictionPartition,
    expected_prediction_columns,
)
from src.targets import (
    TARGET_RELEVANCE_GRADE,
    TargetConfig,
    TargetDatasetReference,
    TargetNameSchema,
)


def _digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _reference(stage: ArtifactStage, name: str, marker: str) -> ArtifactReference:
    digest = _digest(marker)
    return ArtifactReference(
        artifact_id=digest,
        stage=stage,
        name=name,
        manifest_path=f"{stage.value}/{digest}/manifest.json",
        manifest_sha256=digest,
        schema_version="1",
    )


def _target_reference() -> TargetDatasetReference:
    return TargetDatasetReference(
        dataset_id=_digest("diagnostic-targets"),
        dataset_name="market_targets",
        manifest_path="targets/market_targets/manifest.json",
        manifest_sha256=_digest("diagnostic-target-manifest"),
        schema_version="1",
        data_fingerprint=_digest("diagnostic-target-values"),
    )


def _target_names(family: ModelFamily) -> tuple[str, str]:
    if family is ModelFamily.QUANTILE:
        return TARGET_MAX_RETURN, TARGET_MAX_RETURN
    if family is ModelFamily.CLASSIFICATION:
        name = TargetNameSchema(TargetConfig()).for_horizon(5).return_at_least_threshold
        return name, name
    return TARGET_RELEVANCE, TARGET_RELEVANCE_GRADE


def _key(family: ModelFamily, fold_id: int = 0) -> ModelKey:
    target, _ = _target_names(family)
    return ModelKey(
        ModelStage.STAGE_B if family is ModelFamily.RANKING else ModelStage.STAGE_A,
        family,
        target,
        5,
        fold_id,
        quantiles=(0.1, 0.5, 0.9) if family is ModelFamily.QUANTILE else (),
    )


def _aligned(tmp_path, family: ModelFamily):
    key = _key(family)
    dates = pd.to_datetime(["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"])
    symbols = ("AAA", "BBB", "CCC")
    model_target, label = _target_names(family)
    prediction_columns = expected_prediction_columns(key)
    prediction_rows: list[dict[str, object]] = []
    target_rows: list[dict[str, object]] = []
    schema = TargetNameSchema(TargetConfig())
    for partition in PredictionPartition:
        partition_dates = dates + (
            pd.Timedelta(days=30)
            if partition is PredictionPartition.TEST
            else pd.Timedelta(0)
        )
        for date_index, date in enumerate(partition_dates):
            for symbol_index, symbol in enumerate(symbols):
                if family is ModelFamily.QUANTILE:
                    realized: float | int = (
                        0.02 * (symbol_index + 1) + 0.01 * date_index
                    )
                    median = float(realized) + (0.01 if symbol_index == 0 else 0.0)
                    predictions = {
                        "Raw_Q10": median - 0.02,
                        "Raw_Q50": median,
                        "Raw_Q90": median + 0.03,
                        "Q10": median - 0.02,
                        "Q50": median,
                        "Q90": median + 0.03,
                        "QuantileProjected": False,
                    }
                elif family is ModelFamily.CLASSIFICATION:
                    realized = int((date_index + symbol_index) % 2 == 0)
                    probability = (0.75 if realized else 0.25) - 0.05 * symbol_index
                    predictions = {
                        "RawProbability": probability + 0.05,
                        "CalibratedProbability": probability,
                    }
                else:
                    realized = symbol_index + date_index + 1
                    predictions = {
                        "RankingScore": float(symbol_index + 1),
                        "Rank": 3 - symbol_index,
                    }
                prediction_rows.append(
                    {
                        "Date": date,
                        "Symbol": symbol,
                        "Horizon": 5,
                        "Fold": 0,
                        "Partition": partition.value,
                        "Target": model_target,
                        "ModelFamily": family.value,
                        **predictions,
                    }
                )
                target_rows.append(
                    {
                        "Date": date,
                        "Symbol": symbol,
                        "Horizon": 5,
                        schema.entry_date: date + pd.Timedelta(days=1),
                        schema.entry_price: 100.0,
                        schema.label_end_date: date + pd.Timedelta(days=5),
                        schema.label_available: True,
                        label: realized,
                    }
                )
    prediction_set = ModelPredictionSet(
        key=key,
        values=pd.DataFrame(prediction_rows).loc[
            :, (*IDENTITY_COLUMNS, *prediction_columns)
        ],
        model_reference=_reference(
            ArtifactStage.MODELS,
            f"trained_model:{key.name}",
            f"diagnostic-model-{family.value}",
        ),
        dataset_reference=_reference(
            ArtifactStage.DATASETS,
            f"model_dataset:{model_target}:h5:f0",
            f"diagnostic-dataset-{family.value}",
        ),
        dataset_fingerprint=_digest(f"diagnostic-dataset-values-{family.value}"),
    )
    targets = pd.DataFrame(target_rows)
    if family is ModelFamily.QUANTILE:
        targets[label] = targets[label].astype("float32")
    return PredictionLabelAligner(Paths(project_root=tmp_path)).align_loaded(
        EvaluationKey(key, PredictionPartition.VALIDATION),
        prediction_set,
        targets,
        prediction_reference=_reference(
            ArtifactStage.PREDICTIONS,
            f"model_predictions:{key.name}",
            f"diagnostic-prediction-{family.value}",
        ),
        target_reference=_target_reference(),
        target_config=TargetConfig(),
    )


def _context(observations, *, include_sector: bool = True) -> DiagnosticContextFrame:
    identity = observations.values.loc[:, ["Date", "Symbol"]].drop_duplicates()
    frame = identity.assign(
        MarketRegime=lambda value: value["Date"].map(
            {
                pd.Timestamp("2023-12-29"): "bear",
                pd.Timestamp("2024-01-02"): "bear",
                pd.Timestamp("2024-01-03"): "bull",
                pd.Timestamp("2024-01-04"): "bull",
            }
        )
    )
    sector_column = None
    if include_sector:
        frame["Sector"] = frame["Symbol"].map(
            {"AAA": "bank", "BBB": "industry", "CCC": "industry"}
        )
        sector_column = "Sector"
    frame = frame.sort_values(["Date", "Symbol"], ignore_index=True)
    return DiagnosticContextFrame(
        values=frame,
        regime_column="MarketRegime",
        sector_column=sector_column,
        source_reference=_reference(
            ArtifactStage.FEATURES,
            "cross_sectional_features",
            "diagnostic-context",
        ),
    )


def _config(**diagnostic_overrides) -> EvaluationConfig:
    return EvaluationConfig(
        diagnostics=DiagnosticsEvaluationConfig(**diagnostic_overrides),
        ranking=RankingEvaluationConfig(
            top_k_values=(2,),
            minimum_group_size=2,
            maximum_relevance_grade=31,
        ),
    )


@pytest.mark.parametrize(
    "family",
    [ModelFamily.QUANTILE, ModelFamily.CLASSIFICATION, ModelFamily.RANKING],
)
def test_diagnostics_cover_all_model_families(tmp_path, family) -> None:
    observations = _aligned(tmp_path, family)
    result = EvaluationDiagnosticsEvaluator(_config()).evaluate(
        observations,
        _context(observations),
    )

    assert result.key == observations.key
    assert [value.label for value in result.temporal] == ["2023", "2024"]
    assert [value.label for value in result.regimes] == ["bear", "bull"]
    assert [value.label for value in result.sectors] == ["bank", "industry"]
    assert result.cross_sectional.dimension is DiagnosticDimension.CROSS_SECTIONAL
    assert result.cross_sectional.rows == len(observations.values)
    assert result.cross_sectional.metrics["mean_daily_universe_size"].value == 3.0
    assert "mean_daily_ndcg_at_2" in result.cross_sectional.metrics
    assert result.context_fingerprint == _context(observations).data_fingerprint


def test_quantile_diagnostics_report_calibration_and_cross_sectional_quality(
    tmp_path,
) -> None:
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    result = EvaluationDiagnosticsEvaluator(_config()).evaluate(
        observations,
        _context(observations),
    )
    metrics = result.cross_sectional.metrics

    assert metrics["median_mae"].value is not None
    assert metrics["mean_pinball_loss"].value is not None
    assert metrics["central_interval_coverage"].value is not None
    assert metrics["mean_daily_spearman"].value is not None


def test_classifier_diagnostics_use_calibrated_probability(tmp_path) -> None:
    observations = _aligned(tmp_path, ModelFamily.CLASSIFICATION)
    result = EvaluationDiagnosticsEvaluator(_config()).evaluate(
        observations,
        _context(observations, include_sector=False),
    )

    assert result.sectors == ()
    assert result.cross_sectional.metrics["calibrated_brier_score"].value is not None
    assert result.cross_sectional.metrics["calibrated_log_loss"].value is not None


def test_small_temporal_slice_is_excluded_with_explicit_coverage(tmp_path) -> None:
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    result = EvaluationDiagnosticsEvaluator(_config(minimum_slice_rows=4)).evaluate(
        observations, _context(observations)
    )

    assert [value.label for value in result.temporal] == ["2024"]
    exclusion = next(
        value
        for value in result.excluded
        if value.dimension is DiagnosticDimension.TEMPORAL
    )
    assert exclusion.label == "2023"
    assert exclusion.rows == 3


def test_diagnostics_reject_missing_or_misconfigured_context(tmp_path) -> None:
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    context = _context(observations)
    incomplete = DiagnosticContextFrame(
        values=context.values.iloc[1:].reset_index(drop=True),
        regime_column="MarketRegime",
        sector_column="Sector",
        source_reference=context.source_reference,
    )
    with pytest.raises(DataValidationError, match="Every diagnostic observation"):
        EvaluationDiagnosticsEvaluator(_config()).evaluate(observations, incomplete)

    wrong_policy = _config(regime_column="Regime")
    with pytest.raises(ArtifactContractError, match="regime column"):
        EvaluationDiagnosticsEvaluator(wrong_policy).evaluate(observations, context)


def test_context_contract_rejects_future_stage_or_noncanonical_rows(tmp_path) -> None:
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    context = _context(observations)
    with pytest.raises(ArtifactContractError, match="feature artifact"):
        DiagnosticContextFrame(
            values=context.values,
            regime_column="MarketRegime",
            sector_column="Sector",
            source_reference=_reference(
                ArtifactStage.TARGETS,
                "future_labels",
                "invalid-context-stage",
            ),
        )


def test_context_loader_projects_only_declared_feature_columns(tmp_path) -> None:
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    context = _context(observations)

    class Reader:
        def __init__(self) -> None:
            self.calls: list[tuple[ArtifactReference, tuple[str, ...]]] = []

        def iter_partitions(self, reference, *, columns=None):
            self.calls.append((reference, columns))
            yield SimpleNamespace(dataframe=context.values.loc[:, columns])

    reader = Reader()
    loaded = DiagnosticContextLoader(
        Paths(project_root=tmp_path),
        reader=reader,
    ).load(
        context.source_reference,
        regime_column="MarketRegime",
        sector_column="Sector",
    )

    assert reader.calls == [
        (
            context.source_reference,
            ("Date", "Symbol", "MarketRegime", "Sector"),
        )
    ]
    assert loaded.data_fingerprint == context.data_fingerprint
    with pytest.raises(DataValidationError, match="canonical ordering"):
        DiagnosticContextFrame(
            values=context.values.iloc[::-1].reset_index(drop=True),
            regime_column="MarketRegime",
            sector_column="Sector",
            source_reference=context.source_reference,
        )


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"temporal_frequency": "week"}, ValueError),
        ({"minimum_slice_rows": 0}, ValueError),
        ({"minimum_cross_section_size": 1}, ValueError),
        ({"regime_column": "Sector", "sector_column": "Sector"}, ValueError),
        ({"include_sector_slices": 1}, TypeError),
    ],
)
def test_diagnostics_configuration_is_strict(kwargs, error) -> None:
    with pytest.raises(error):
        DiagnosticsEvaluationConfig(**kwargs)


@pytest.mark.parametrize("family", [ModelFamily.QUANTILE, ModelFamily.CLASSIFICATION, ModelFamily.RANKING])
def test_explicitly_omitted_context_retains_other_diagnostics(tmp_path, family):
    from src.evaluation.coordinator import _add_diagnostic_metrics
    observations = _aligned(tmp_path, family)
    original = _context(observations)
    context = DiagnosticContextFrame(
        values=original.values.loc[:, ["Date", "Symbol"]],
        regime_column=None, source_reference=original.source_reference,
    )
    result = EvaluationDiagnosticsEvaluator(_config(
        include_regime_slices=False, include_sector_slices=False,
    )).evaluate(observations, context)
    assert result.temporal
    assert result.cross_sectional.metrics
    assert not result.regimes and not result.sectors
    assert {item.dimension for item in result.excluded} >= {
        DiagnosticDimension.REGIME, DiagnosticDimension.SECTOR}
    metrics = {}
    _add_diagnostic_metrics(metrics, result)
    for dimension in ("regime", "sector"):
        metric = metrics[f"diagnostic__{dimension}__availability"]
        assert metric.value is None
        assert "omitted by explicit evaluation configuration" in metric.undefined_reason
    # Missing regime labels still fail under the default strict policy.
    with pytest.raises(ArtifactContractError, match="regime column"):
        EvaluationDiagnosticsEvaluator(_config()).evaluate(observations, context)


def test_context_loader_can_project_identity_only(tmp_path):
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    original = _context(observations)
    seen = []
    def partitions(reference, *, columns):
        seen.append(columns)
        return [SimpleNamespace(dataframe=original.values.loc[:, list(columns)])]
    context = DiagnosticContextLoader(reader=SimpleNamespace(iter_partitions=partitions)).load(
        original.source_reference, regime_column=None,
    )
    assert seen == [("Date", "Symbol")]
    assert context.regime_column is None and context.sector_column is None


def test_omissions_survive_persisted_metric_codec(tmp_path):
    from src.evaluation.coordinator import _add_diagnostic_metrics
    from src.evaluation import EvaluationMetricSet
    from src.evaluation.persistence.codec import _metric_set_to_dict, _metric_set_from_dict
    observations = _aligned(tmp_path, ModelFamily.QUANTILE)
    source = _context(observations)
    context = DiagnosticContextFrame(source.values[["Date", "Symbol"]], None, source.source_reference)
    result = EvaluationDiagnosticsEvaluator(_config(
        include_regime_slices=False, include_sector_slices=False,
    )).evaluate(observations, context)
    metrics = {}
    _add_diagnostic_metrics(metrics, result)
    values = result.cross_sectional
    saved = EvaluationMetricSet(
        key=result.key, metrics=metrics, rows=values.rows, dates=values.dates,
        start_date=values.start_date, end_date=values.end_date,
        observation_fingerprint=values.observation_fingerprint,
    )
    restored = _metric_set_from_dict(_metric_set_to_dict(saved))
    assert restored == saved
    assert restored.metrics['diagnostic__sector__availability'].undefined_reason


def test_regime_opt_out_is_explicit_and_changes_policy_identity():
    from src.core.provenance import configuration_fingerprint
    assert _config().diagnostics.include_regime_slices is True
    assert configuration_fingerprint(_config()) != configuration_fingerprint(
        _config(include_regime_slices=False))
    with pytest.raises(TypeError, match="include_regime_slices"):
        _config(include_regime_slices="false")
