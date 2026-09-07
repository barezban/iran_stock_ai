from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import ArtifactContractError
from src.inference import DailyInferenceConfig, DailyQuantilePredictor
from src.models import ModelFamily
from src.models.quantile import quantile_label


DATE = pd.Timestamp("2026-09-05")


class QuantileAdapter:
    def __init__(self, key, raw: np.ndarray):
        self.model_key = key
        self.feature_columns = ("FeatureA",)
        self.raw = raw
        self.calls = 0

    def predict_quantiles(self, X: pd.DataFrame):
        self.calls += 1
        labels = tuple(quantile_label(value) for value in self.model_key.quantiles)
        raw = pd.DataFrame(self.raw, columns=labels, index=X.index)
        misleading_adapter_projection = pd.DataFrame(
            np.full_like(self.raw, 99.0),
            columns=labels,
            index=X.index,
        )
        return SimpleNamespace(
            raw_values=raw,
            values=misleading_adapter_projection,
            projected=True,
        )


class ValidatedFeatures:
    def __init__(self):
        self.dataframe = pd.DataFrame(
            {
                "Date": [DATE, DATE],
                "Symbol": ["AAA", "BBB"],
                "FeatureA": [1.0, 2.0],
            }
        )
        self.snapshot = SimpleNamespace(trading_date=DATE)

    def for_model(self, _key):
        return self.dataframe.loc[:, ["FeatureA"]]


def _bundle(raw: np.ndarray):
    config = DailyInferenceConfig(horizons=(5,))
    keys = tuple(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.QUANTILE
    )
    adapters = {key: QuantileAdapter(key, raw.copy()) for key in keys}
    models = {
        key: SimpleNamespace(
            adapter=adapter,
            reference=SimpleNamespace(
                reference=SimpleNamespace(
                    artifact_id=f"{index + 1:064x}",
                )
            ),
        )
        for index, (key, adapter) in enumerate(adapters.items())
    }
    bundle = SimpleNamespace(
        expected_keys=config.expected_model_keys(),
        models=models,
        pinned=SimpleNamespace(bundle_id="a" * 64, generation=7),
    )
    return config, bundle, adapters


def test_isotonic_crossing_projection_is_deterministic_and_row_local() -> None:
    predictor = DailyQuantilePredictor(DailyInferenceConfig(horizons=(5,)))
    raw = np.asarray(
        [
            [0.30, 0.10, 0.20],
            [0.10, 0.30, 0.20],
            [0.30, 0.20, 0.10],
            [0.10, 0.20, 0.30],
        ]
    )

    corrected, changed = predictor.correct_crossings(raw)
    repeated, repeated_changed = predictor.correct_crossings(raw)

    np.testing.assert_allclose(
        corrected,
        [
            [0.20, 0.20, 0.20],
            [0.10, 0.25, 0.25],
            [0.20, 0.20, 0.20],
            [0.10, 0.20, 0.30],
        ],
    )
    np.testing.assert_array_equal(changed, [True, True, True, False])
    np.testing.assert_array_equal(repeated, corrected)
    np.testing.assert_array_equal(repeated_changed, changed)
    np.testing.assert_array_equal(raw[3], corrected[3])


@pytest.mark.parametrize(
    "raw",
    [
        np.asarray([[0.1, 0.2]]),
        np.asarray([[0.1, np.inf, 0.3]]),
        np.asarray([0.1, 0.2, 0.3]),
    ],
)
def test_crossing_projection_rejects_invalid_raw_matrices(raw: np.ndarray) -> None:
    predictor = DailyQuantilePredictor(DailyInferenceConfig(horizons=(5,)))

    with pytest.raises(ArtifactContractError, match="finite rows-by-quantiles"):
        predictor.correct_crossings(raw)


def test_quantile_predictor_preserves_raw_and_ignores_adapter_projection() -> None:
    raw = np.asarray([[0.30, 0.10, 0.20], [0.10, 0.20, 0.30]])
    config, bundle, adapters = _bundle(raw)
    predictor = DailyQuantilePredictor(config)

    result = predictor.predict(ValidatedFeatures(), bundle)

    assert result.summary.family is ModelFamily.QUANTILE
    assert result.summary.row_count == 6
    assert result.summary.model_keys == tuple(adapters)
    assert all(adapter.calls == 1 for adapter in adapters.values())
    first_target = result.dataframe.loc[
        result.dataframe["Target"] == config.quantile_targets[0]
    ].sort_values("Symbol")
    np.testing.assert_allclose(first_target["RawQ10"], [0.30, 0.10])
    np.testing.assert_allclose(first_target["RawQ50"], [0.10, 0.20])
    np.testing.assert_allclose(first_target["RawQ90"], [0.20, 0.30])
    np.testing.assert_allclose(first_target["Q10"], [0.20, 0.10])
    np.testing.assert_allclose(first_target["Q50"], [0.20, 0.20])
    np.testing.assert_allclose(first_target["Q90"], [0.20, 0.30])
    assert first_target["QuantileCrossingCorrected"].tolist() == [True, False]
    assert not result.dataframe[["Q10", "Q50", "Q90"]].eq(99.0).any().any()


def test_quantile_predictor_is_deterministic_across_repeated_runs() -> None:
    raw = np.asarray([[0.30, 0.10, 0.20], [0.10, 0.20, 0.30]])
    config, first_bundle, _ = _bundle(raw)
    _, second_bundle, _ = _bundle(raw)
    predictor = DailyQuantilePredictor(config)

    first = predictor.predict(ValidatedFeatures(), first_bundle)
    second = predictor.predict(ValidatedFeatures(), second_bundle)

    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)
    assert first.summary.data_fingerprint == second.summary.data_fingerprint


def test_quantile_predictor_rejects_reordered_raw_columns() -> None:
    raw = np.asarray([[0.10, 0.20, 0.30], [0.10, 0.20, 0.30]])
    config, bundle, adapters = _bundle(raw)
    adapter = next(iter(adapters.values()))
    original_predict = adapter.predict_quantiles

    def reordered(X):
        prediction = original_predict(X)
        prediction.raw_values = prediction.raw_values.loc[:, ["Q50", "Q10", "Q90"]]
        return prediction

    adapter.predict_quantiles = reordered

    with pytest.raises(ArtifactContractError, match="output schema is invalid"):
        DailyQuantilePredictor(config).predict(ValidatedFeatures(), bundle)
