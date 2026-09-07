from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.core.exceptions import ArtifactContractError
from src.inference import DailyClassifierPredictor, DailyInferenceConfig
from src.models import ModelFamily


DATE = pd.Timestamp("2026-09-05")


class Calibrator:
    def __init__(self, key, *, output: object | None = None):
        self.model_key_fingerprint = key.data_fingerprint
        self.data_fingerprint = "c" * 64
        self.output = output
        self.calls = 0
        self.last_raw = None

    def predict(self, raw):
        self.calls += 1
        self.last_raw = np.asarray(raw).copy()
        if self.output is not None:
            return self.output
        return 0.1 + 0.8 * np.asarray(raw)


class Classifier:
    def __init__(self, key, adapter, raw: object, *, calibrated: object | None = None):
        self.adapter = adapter
        self.calibrator = Calibrator(key, output=calibrated)
        self.raw = raw
        self.calls = 0

    def predict_raw_probability(self, _X):
        self.calls += 1
        return self.raw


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


def _bundle(
    raw: object = np.asarray([0.25, 0.75]),
    *,
    calibrated: object | None = None,
):
    config = DailyInferenceConfig(horizons=(5,))
    keys = tuple(
        key
        for key in config.expected_model_keys()
        if key.family is ModelFamily.CLASSIFICATION
    )
    classifiers = {}
    models = {}
    for index, key in enumerate(keys):
        adapter = SimpleNamespace(model_key=key, feature_columns=("FeatureA",))
        classifier = Classifier(key, adapter, raw, calibrated=calibrated)
        classifiers[key] = classifier
        models[key] = SimpleNamespace(
            adapter=adapter,
            calibrated_classifier=classifier,
            report=SimpleNamespace(
                calibrator_fingerprint=classifier.calibrator.data_fingerprint
            ),
            reference=SimpleNamespace(
                reference=SimpleNamespace(artifact_id=f"{index + 1:064x}")
            ),
        )
    bundle = SimpleNamespace(
        expected_keys=config.expected_model_keys(),
        models=models,
        pinned=SimpleNamespace(bundle_id="a" * 64, generation=7),
    )
    return config, bundle, classifiers


def test_classifier_predictor_preserves_raw_and_calibrated_probabilities() -> None:
    config, bundle, classifiers = _bundle()

    result = DailyClassifierPredictor(config).predict(ValidatedFeatures(), bundle)

    assert result.summary.family is ModelFamily.CLASSIFICATION
    assert result.summary.row_count == 4
    assert result.summary.model_keys == tuple(classifiers)
    assert result.dataframe["RawProbability"].tolist() == [0.25, 0.75] * 2
    assert result.dataframe["CalibratedProbability"].tolist() == pytest.approx(
        [0.30, 0.70] * 2
    )
    assert all(value.calls == 1 for value in classifiers.values())
    assert all(value.calibrator.calls == 1 for value in classifiers.values())
    for classifier in classifiers.values():
        np.testing.assert_array_equal(classifier.calibrator.last_raw, [0.25, 0.75])


def test_classifier_probability_bounds_are_inclusive() -> None:
    config, bundle, _ = _bundle(
        np.asarray([0.0, 1.0]),
        calibrated=np.asarray([1.0, 0.0]),
    )

    result = DailyClassifierPredictor(config).predict(ValidatedFeatures(), bundle)

    assert result.dataframe["RawProbability"].tolist() == [0.0, 1.0] * 2
    assert result.dataframe["CalibratedProbability"].tolist() == [1.0, 0.0] * 2


@pytest.mark.parametrize(
    ("raw", "calibrated", "message"),
    [
        (np.asarray([np.nan, 0.5]), None, "raw probabilities"),
        (np.asarray([-0.1, 0.5]), None, "raw probabilities"),
        (np.asarray([0.1, 1.1]), None, "raw probabilities"),
        (np.asarray([[0.1, 0.2]]), None, "raw probabilities"),
        (np.asarray([0.1, 0.2]), np.asarray([np.inf, 0.3]), "calibrated"),
        (np.asarray([0.1, 0.2]), np.asarray([0.1, 1.2]), "calibrated"),
        (np.asarray([0.1, 0.2]), np.asarray([[0.1, 0.2]]), "calibrated"),
    ],
)
def test_classifier_predictor_rejects_invalid_probability_vectors(
    raw: object,
    calibrated: object | None,
    message: str,
) -> None:
    config, bundle, _ = _bundle(raw, calibrated=calibrated)

    with pytest.raises(ArtifactContractError, match=message):
        DailyClassifierPredictor(config).predict(ValidatedFeatures(), bundle)


def test_classifier_predictor_rejects_calibrator_lineage_mismatch() -> None:
    config, bundle, classifiers = _bundle()
    classifier = next(iter(classifiers.values()))
    classifier.calibrator.model_key_fingerprint = "0" * 64

    with pytest.raises(ArtifactContractError, match="calibrator lineage differs"):
        DailyClassifierPredictor(config).predict(ValidatedFeatures(), bundle)


def test_classifier_predictor_is_deterministic_across_repeated_runs() -> None:
    config, first_bundle, _ = _bundle()
    _, second_bundle, _ = _bundle()
    predictor = DailyClassifierPredictor(config)

    first = predictor.predict(ValidatedFeatures(), first_bundle)
    second = predictor.predict(ValidatedFeatures(), second_bundle)

    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)
    assert first.summary.data_fingerprint == second.summary.data_fingerprint
