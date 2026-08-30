"""Focused runtime tests for the common XGBoost estimator adapter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from config.constants import TARGET_MAX_RETURN
from src.core.cache import fingerprint
from src.core.exceptions import ModelTrainingError
from src.models import (
    ModelFamily,
    ModelKey,
    ModelStage,
    XGBoostEstimatorAdapter,
)


class _BinaryAdapter(XGBoostEstimatorAdapter):
    @classmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        return xgb.XGBClassifier


class _NonFinitePredictionAdapter(_BinaryAdapter):
    def _predict_estimator(
        self,
        estimator: xgb.XGBModel,
        X: pd.DataFrame,
    ) -> object:
        return np.full(len(X), np.nan)


def _key() -> ModelKey:
    return ModelKey(
        stage=ModelStage.STAGE_A,
        family=ModelFamily.CLASSIFICATION,
        target_name=TARGET_MAX_RETURN,
        horizon=5,
        fold_id=0,
    )


def _parameters() -> dict[str, object]:
    return {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_estimators": 20,
        "learning_rate": 0.1,
        "max_depth": 2,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "random_state": 13,
        "n_jobs": 1,
        "tree_method": "hist",
        "device": "cpu",
        "early_stopping_rounds": 3,
        "verbosity": 0,
    }


def _data() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rng = np.random.default_rng(11)
    index = pd.RangeIndex(80)
    first = rng.normal(size=len(index))
    second = rng.normal(size=len(index))
    X = pd.DataFrame(
        {"FeatureA": first, "FeatureB": second},
        index=index,
    )
    y = pd.Series(
        (first + second * 0.3 > 0.0).astype("int8"),
        index=index,
        name="Target",
    )
    weights = pd.Series(
        np.linspace(0.5, 1.0, len(index)),
        index=index,
        name="sample_weight",
    )
    return X, y, weights


def test_adapter_fits_with_validation_and_preserves_caller_inputs() -> None:
    X, y, weights = _data()
    X_train, X_validation = X.iloc[:60].copy(), X.iloc[60:].copy()
    y_train, y_validation = y.iloc[:60].copy(), y.iloc[60:].copy()
    train_weight = weights.iloc[:60].copy()
    validation_weight = weights.iloc[60:].copy()
    before = tuple(
        fingerprint(value)
        for value in (
            X_train,
            y_train,
            train_weight,
            X_validation,
            y_validation,
            validation_weight,
        )
    )
    adapter = _BinaryAdapter(_key(), _parameters())

    fitted = adapter.fit_with_validation(
        X_train,
        y_train,
        X_validation=X_validation,
        y_validation=y_validation,
        sample_weight=train_weight,
        validation_weight=validation_weight,
    )

    after = tuple(
        fingerprint(value)
        for value in (
            X_train,
            y_train,
            train_weight,
            X_validation,
            y_validation,
            validation_weight,
        )
    )
    assert fitted is adapter
    assert adapter.is_fitted
    assert adapter.feature_columns == ("FeatureA", "FeatureB")
    assert adapter.last_fit_report is not None
    assert adapter.last_fit_report.training_rows == 60
    assert adapter.last_fit_report.validation_rows == 20
    assert before == after
    prediction = adapter.predict(X_validation)
    assert prediction.shape == (20,)
    assert np.isfinite(prediction).all()


def test_fit_without_validation_removes_early_stopping_requirement() -> None:
    X, y, weights = _data()
    adapter = _BinaryAdapter(_key(), _parameters())

    adapter.fit(X, y, sample_weight=weights)

    assert adapter.last_fit_report is not None
    assert adapter.last_fit_report.validation_rows == 0
    assert adapter.last_fit_report.validation_fingerprint is None
    assert adapter.best_iteration is None


def test_adapter_enforces_feature_order_and_alignment() -> None:
    X, y, weights = _data()
    adapter = _BinaryAdapter(_key(), _parameters()).fit(X, y, sample_weight=weights)

    with pytest.raises(ValueError, match="columns and order"):
        adapter.predict(X.loc[:, ["FeatureB", "FeatureA"]])
    with pytest.raises(ValueError, match="align exactly"):
        _BinaryAdapter(_key(), _parameters()).fit(
            X,
            y.set_axis(pd.RangeIndex(1, len(y) + 1)),
        )
    with pytest.raises(ValueError, match="sample_weight"):
        _BinaryAdapter(_key(), _parameters()).fit(
            X,
            y,
            sample_weight=weights.set_axis(pd.RangeIndex(1, len(weights) + 1)),
        )


def test_adapter_allows_missing_features_but_rejects_infinity_and_bad_targets() -> None:
    X, y, _weights = _data()
    with_missing = X.copy()
    with_missing.loc[0, "FeatureA"] = np.nan
    _BinaryAdapter(_key(), _parameters()).fit(with_missing, y)

    with_infinity = X.copy()
    with_infinity.loc[0, "FeatureA"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        _BinaryAdapter(_key(), _parameters()).fit(with_infinity, y)

    bad_target = y.astype("float64")
    bad_target.iloc[0] = np.nan
    with pytest.raises(ValueError, match="target must contain finite"):
        _BinaryAdapter(_key(), _parameters()).fit(X, bad_target)


def test_adapter_rejects_unfitted_prediction_and_refitting() -> None:
    X, y, _weights = _data()
    adapter = _BinaryAdapter(_key(), _parameters())

    with pytest.raises(ModelTrainingError, match="not fitted"):
        adapter.predict(X)
    adapter.fit(X, y)
    with pytest.raises(ModelTrainingError, match="cannot be fitted twice"):
        adapter.fit(X, y)


def test_native_ubj_round_trip_preserves_identity_schema_and_predictions(
    tmp_path,
) -> None:
    X, y, weights = _data()
    adapter = _BinaryAdapter(_key(), _parameters()).fit(
        X,
        y,
        sample_weight=weights,
    )
    expected = adapter.predict(X)
    path = tmp_path / "model.ubj"

    written = adapter.save(path)
    loaded = _BinaryAdapter.load(path)

    assert written == path
    assert loaded.model_key == adapter.model_key
    assert loaded.feature_columns == adapter.feature_columns
    assert loaded.training_fingerprint == adapter.training_fingerprint
    assert loaded.last_fit_report == adapter.last_fit_report
    np.testing.assert_array_equal(loaded.predict(X), expected)
    with pytest.raises(FileExistsError):
        adapter.save(path)


def test_native_persistence_rejects_wrong_extension_and_wrong_adapter_class(
    tmp_path,
) -> None:
    X, y, _weights = _data()
    adapter = _BinaryAdapter(_key(), _parameters()).fit(X, y)

    with pytest.raises(ValueError, match="must end"):
        adapter.save(tmp_path / "model.joblib")
    path = adapter.save(tmp_path / "model.json")
    with pytest.raises(ModelTrainingError, match="different adapter class"):
        _NonFinitePredictionAdapter.load(path)


def test_adapter_rejects_nonfinite_backend_predictions() -> None:
    X, y, _weights = _data()
    adapter = _NonFinitePredictionAdapter(_key(), _parameters()).fit(X, y)

    with pytest.raises(ModelTrainingError, match="non-finite"):
        adapter.predict(X)


def test_parameters_are_immutable_and_json_compatible() -> None:
    parameters = _parameters()
    parameters["monotone_constraints"] = (1, 0)
    adapter = _BinaryAdapter(_key(), parameters)
    parameters["n_estimators"] = 999

    assert adapter.parameters["n_estimators"] == 20
    assert adapter.parameters["monotone_constraints"] == (1, 0)
    with pytest.raises(TypeError):
        adapter.parameters["n_estimators"] = 1  # type: ignore[index]
