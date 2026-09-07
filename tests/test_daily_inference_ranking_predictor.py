from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import DailyInferenceConfig, DailyRankingPredictor
from src.models import ModelFamily


DATE = pd.Timestamp("2026-09-05")
PRIOR_DATE = pd.Timestamp("2026-09-04")


class RankingAdapter:
    def __init__(self, key, *, output: object | None = None):
        self.model_key = key
        self.feature_columns = ("FeatureA",)
        self.output = output
        self.calls = 0

    def predict_score(self, X: pd.DataFrame):
        self.calls += 1
        if self.output is not None:
            return self.output
        direction = 1.0 if self.model_key.horizon == 5 else -1.0
        return direction * X["FeatureA"].to_numpy(dtype=np.float64)


class ValidatedFeatures:
    def __init__(self, dataframe: pd.DataFrame):
        self.dataframe = dataframe
        self.snapshot = SimpleNamespace(trading_date=DATE)

    def for_model(self, _key):
        return self.dataframe.loc[:, ["FeatureA"]]


def _features() -> ValidatedFeatures:
    return ValidatedFeatures(
        pd.DataFrame(
            {
                "Date": [PRIOR_DATE] * 3 + [DATE] * 3,
                "Symbol": ["BBB", "AAA", "CCC", "CCC", "AAA", "BBB"],
                "FeatureA": [1.0, 1.0, 0.0, 5.0, 2.0, 5.0],
            }
        )
    )


def _bundle(*, output: object | None = None):
    config = DailyInferenceConfig(horizons=(5, 10))
    keys = tuple(
        key for key in config.expected_model_keys() if key.family is ModelFamily.RANKING
    )
    adapters = {key: RankingAdapter(key, output=output) for key in keys}
    models = {
        key: SimpleNamespace(
            adapter=adapter,
            reference=SimpleNamespace(
                reference=SimpleNamespace(artifact_id=f"{index + 1:064x}")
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


def _ranks(result) -> dict[tuple[pd.Timestamp, int, str], int]:
    return {
        (row.Date, row.Horizon, row.Symbol): row.DailyRank
        for row in result.dataframe.itertuples()
    }


def test_ranking_predictor_scores_and_ranks_each_date_horizon_independently() -> None:
    config, bundle, adapters = _bundle()

    result = DailyRankingPredictor(config).predict(_features(), bundle)

    assert result.summary.family is ModelFamily.RANKING
    assert result.summary.row_count == 12
    assert result.summary.model_keys == tuple(adapters)
    assert result.summary.prediction_data_fingerprint == fingerprint(result.dataframe)
    assert all(adapter.calls == 1 for adapter in adapters.values())
    assert tuple(result.dataframe.columns) == (
        "Date",
        "Symbol",
        "Horizon",
        "Target",
        "ModelFamily",
        "ChampionBundleId",
        "ChampionGeneration",
        "ModelArtifactId",
        "RankingScore",
        "DailyRank",
    )
    assert _ranks(result) == {
        (PRIOR_DATE, 5, "AAA"): 1,
        (PRIOR_DATE, 5, "BBB"): 2,
        (PRIOR_DATE, 5, "CCC"): 3,
        (DATE, 5, "AAA"): 3,
        (DATE, 5, "BBB"): 1,
        (DATE, 5, "CCC"): 2,
        (PRIOR_DATE, 10, "AAA"): 2,
        (PRIOR_DATE, 10, "BBB"): 3,
        (PRIOR_DATE, 10, "CCC"): 1,
        (DATE, 10, "AAA"): 1,
        (DATE, 10, "BBB"): 2,
        (DATE, 10, "CCC"): 3,
    }
    assert set(result.dataframe["ChampionBundleId"]) == {"a" * 64}
    assert set(result.dataframe["ChampionGeneration"]) == {7}


def test_ranking_ties_are_independent_of_feature_row_order() -> None:
    config, first_bundle, _ = _bundle()
    _, second_bundle, _ = _bundle()
    original = _features()
    reordered = ValidatedFeatures(
        original.dataframe.sample(frac=1.0, random_state=42).reset_index(drop=True)
    )
    predictor = DailyRankingPredictor(config)

    first = predictor.predict(original, first_bundle)
    second = predictor.predict(reordered, second_bundle)

    assert _ranks(first) == _ranks(second)
    assert first.summary.data_fingerprint == second.summary.data_fingerprint
    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)


@pytest.mark.parametrize(
    "output",
    [
        np.asarray([1.0]),
        np.asarray([[1.0] * 6]),
        np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, np.nan]),
        np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, np.inf]),
    ],
)
def test_ranking_predictor_rejects_invalid_score_vectors(output: object) -> None:
    config, bundle, _ = _bundle(output=output)

    with pytest.raises(ArtifactContractError, match="finite vector"):
        DailyRankingPredictor(config).predict(_features(), bundle)


def test_ranking_predictor_rejects_adapter_identity_mismatch() -> None:
    config, bundle, adapters = _bundle()
    next(iter(adapters.values())).model_key = next(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.QUANTILE
    )

    with pytest.raises(ArtifactContractError, match="adapter or feature identity"):
        DailyRankingPredictor(config).predict(_features(), bundle)


def test_ranking_predictor_rejects_incomplete_ranker_coverage() -> None:
    config, bundle, _ = _bundle()
    bundle.expected_keys = tuple(
        key
        for key in bundle.expected_keys
        if not (key.family is ModelFamily.RANKING and key.horizon == 10)
    )

    with pytest.raises(ArtifactContractError, match="coverage differs"):
        DailyRankingPredictor(config).predict(_features(), bundle)
