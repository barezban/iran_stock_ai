"""Common validated lifecycle adapter for native XGBoost estimators."""

from __future__ import annotations

import json
import os
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Self

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
import xgboost as xgb

from src.core.base import BaseModel
from src.core.cache import fingerprint
from src.core.exceptions import ModelTrainingError
from src.core.types import PathLikeValue

from ..contracts import (
    ModelBackend,
    ModelFamily,
    ModelIdentity,
    ModelKey,
    ModelStage,
)
from .base import EstimatorFitReport


XGBOOST_ADAPTER_FORMAT_VERSION = "3"
_METADATA_ATTRIBUTE = "iran_stock_ai_adapter_metadata"
_SUPPORTED_SUFFIXES = frozenset({".json", ".ubj"})


def _freeze_json(value: object, *, path: str = "parameters") -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(f"{path} cannot contain non-finite numbers.")
        return float(value)
    if isinstance(value, (tuple, list)):
        return tuple(
            _freeze_json(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    if isinstance(value, Mapping):
        normalized: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"{path} keys must be non-blank strings.")
            normalized[key.strip()] = _freeze_json(
                item,
                path=f"{path}.{key.strip()}",
            )
        return MappingProxyType(normalized)
    raise TypeError(f"{path} contains unsupported value {type(value).__name__}.")


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


class XGBoostEstimatorAdapter(
    BaseModel[pd.DataFrame, pd.Series, np.ndarray],
    ABC,
):
    """Own common validation, fitted state, prediction, and native persistence.

    Subclasses select a concrete sklearn-compatible XGBoost estimator and may
    override ``_fit_estimator`` or ``_predict_estimator`` for task-specific
    requirements such as ranking groups or calibrated probabilities.
    """

    def __init__(
        self,
        model_key: ModelIdentity,
        parameters: Mapping[str, object],
    ) -> None:
        if not isinstance(model_key, ModelIdentity):
            raise TypeError("model_key must satisfy the model identity contract.")
        if model_key.backend is not ModelBackend.XGBOOST:
            raise ValueError("XGBoostEstimatorAdapter requires the xgboost backend.")
        if not isinstance(parameters, Mapping) or not parameters:
            raise ValueError("parameters must be a non-empty mapping.")
        frozen = _freeze_json(parameters)
        if not isinstance(frozen, Mapping):  # pragma: no cover - mapping input above
            raise TypeError("parameters must normalize to a mapping.")
        self.model_key = model_key
        self.parameters = frozen
        self._estimator: xgb.XGBModel | None = None
        self._feature_columns: tuple[str, ...] = ()
        self._training_fingerprint: str | None = None
        self._best_iteration: int | None = None
        self.last_fit_report: EstimatorFitReport | None = None

    @classmethod
    @abstractmethod
    def estimator_class(cls) -> type[xgb.XGBModel]:
        """Return the concrete XGBoost sklearn estimator owned by the adapter."""
        raise NotImplementedError

    @property
    def is_fitted(self) -> bool:
        return self._estimator is not None

    @property
    def feature_columns(self) -> tuple[str, ...]:
        self._require_fitted()
        return self._feature_columns

    @property
    def best_iteration(self) -> int | None:
        self._require_fitted()
        return self._best_iteration

    @property
    def training_fingerprint(self) -> str:
        self._require_fitted()
        assert self._training_fingerprint is not None
        return self._training_fingerprint

    @property
    def estimator(self) -> xgb.XGBModel:
        """Return the fitted backend estimator for specialized wrappers."""
        self._require_fitted()
        assert self._estimator is not None
        return self._estimator

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        sample_weight: pd.Series | None = None,
    ) -> Self:
        """Fit without external validation, disabling configured early stopping."""
        return self.fit_with_validation(
            X,
            y,
            sample_weight=sample_weight,
        )

    def fit_with_validation(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        X_validation: pd.DataFrame | None = None,
        y_validation: pd.Series | None = None,
        sample_weight: pd.Series | None = None,
        validation_weight: pd.Series | None = None,
    ) -> Self:
        """Fit once using an optional, schema-identical validation partition."""
        if self.is_fitted:
            raise ModelTrainingError("An estimator adapter cannot be fitted twice.")
        features, target, weights = self._validated_fit_inputs(
            X,
            y,
            sample_weight,
            partition="training",
        )
        has_validation = X_validation is not None or y_validation is not None
        if has_validation and (X_validation is None or y_validation is None):
            raise ValueError("X_validation and y_validation must be supplied together.")
        if not has_validation and validation_weight is not None:
            raise ValueError("validation_weight requires validation data.")
        validation: tuple[pd.DataFrame, pd.Series, pd.Series | None] | None = None
        if has_validation:
            assert X_validation is not None and y_validation is not None
            validated = self._validated_fit_inputs(
                X_validation,
                y_validation,
                validation_weight,
                partition="validation",
            )
            if tuple(validated[0].columns) != tuple(features.columns):
                raise ValueError(
                    "Validation feature columns and order must match training."
                )
            validation = validated

        input_fingerprints = self._input_fingerprints(
            features,
            target,
            weights,
            validation,
        )
        parameters = dict(self.parameters)
        if validation is None:
            parameters.pop("early_stopping_rounds", None)
        estimator = self.estimator_class()(**parameters)
        if not isinstance(estimator, xgb.XGBModel):
            raise TypeError("estimator_class must construct xgboost.XGBModel.")
        try:
            self._fit_estimator(
                estimator,
                features,
                target,
                sample_weight=weights,
                validation=validation,
            )
        except Exception as error:
            raise ModelTrainingError(
                f"XGBoost fitting failed for {self.model_key.name}: {error}"
            ) from error
        self._assert_inputs_unchanged(
            input_fingerprints,
            features,
            target,
            weights,
            validation,
        )
        self._estimator = estimator
        self._feature_columns = tuple(str(value) for value in features.columns)
        self._training_fingerprint = input_fingerprints["training"]
        self._best_iteration = self._resolved_best_iteration(estimator)
        validation_fingerprint = input_fingerprints.get("validation")
        self.last_fit_report = EstimatorFitReport(
            training_rows=len(features),
            validation_rows=(len(validation[0]) if validation is not None else 0),
            feature_count=len(self._feature_columns),
            training_fingerprint=self._training_fingerprint,
            validation_fingerprint=validation_fingerprint,
            best_iteration=self._best_iteration,
        )
        return self

    def _fit_estimator(
        self,
        estimator: xgb.XGBModel,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        sample_weight: pd.Series | None,
        validation: tuple[pd.DataFrame, pd.Series, pd.Series | None] | None,
    ) -> None:
        kwargs: dict[str, object] = {
            "sample_weight": sample_weight,
            "verbose": False,
        }
        if validation is not None:
            X_validation, y_validation, validation_weight = validation
            kwargs["eval_set"] = [(X_validation, y_validation)]
            if validation_weight is not None:
                kwargs["sample_weight_eval_set"] = [validation_weight]
        estimator.fit(X, y, **kwargs)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict with an exact feature-schema check and finite-output audit."""
        estimator = self.estimator
        features = self._validated_features(X, partition="prediction")
        if tuple(features.columns) != self._feature_columns:
            raise ValueError(
                "Prediction feature columns and order must exactly match training."
            )
        before = fingerprint(features)
        try:
            raw = self._predict_estimator(estimator, features)
        except Exception as error:
            raise ModelTrainingError(
                f"XGBoost prediction failed for {self.model_key.name}: {error}"
            ) from error
        if fingerprint(features) != before:
            raise ModelTrainingError("XGBoost prediction mutated its input frame.")
        prediction = np.asarray(raw)
        if prediction.ndim not in (1, 2) or prediction.shape[0] != len(features):
            raise ModelTrainingError("XGBoost produced an invalid prediction shape.")
        try:
            finite = np.isfinite(prediction.astype(np.float64, copy=False))
        except (TypeError, ValueError) as error:
            raise ModelTrainingError("XGBoost predictions must be numeric.") from error
        if not finite.all():
            raise ModelTrainingError("XGBoost predictions contain non-finite values.")
        return prediction.copy()

    def _predict_estimator(
        self,
        estimator: xgb.XGBModel,
        X: pd.DataFrame,
    ) -> object:
        return estimator.predict(X)

    def save(self, path: PathLikeValue) -> Path:
        """Atomically persist the fitted estimator using XGBoost native IO."""
        estimator = self.estimator
        destination = self._model_path(path)
        if destination.exists():
            raise FileExistsError(f"Model destination already exists: {destination}.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        metadata = self._metadata_payload()
        estimator.get_booster().set_attr(
            **{_METADATA_ATTRIBUTE: json.dumps(metadata, sort_keys=True)}
        )
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.stem}-",
            suffix=destination.suffix,
            dir=destination.parent,
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        try:
            estimator.save_model(temporary)
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            self._fsync_directory(destination.parent)
        finally:
            if temporary.exists():
                temporary.unlink()
        return destination

    @classmethod
    def load(cls, path: PathLikeValue) -> Self:
        """Load native XGBoost state and validate embedded adapter metadata."""
        source = cls._model_path(path)
        if not source.is_file():
            raise FileNotFoundError(f"Model file does not exist: {source}.")
        estimator = cls.estimator_class()()
        if not isinstance(estimator, xgb.XGBModel):
            raise TypeError("estimator_class must construct xgboost.XGBModel.")
        try:
            estimator.load_model(source)
            encoded = estimator.get_booster().attr(_METADATA_ATTRIBUTE)
            if encoded is None:
                raise ValueError("Native model contains no adapter metadata.")
            metadata = json.loads(encoded)
            cls._validate_metadata(metadata)
            expected_class = f"{cls.__module__}.{cls.__qualname__}"
            if metadata["adapter_class"] != expected_class:
                raise ValueError(
                    "Native model was written by a different adapter class."
                )
            key = cls._model_key_from_payload(metadata["model_key"])
            instance = cls._from_persisted_metadata(
                key,
                metadata["parameters"],
                metadata["adapter_state"],
            )
        except Exception as error:
            raise ModelTrainingError(
                f"Failed to load XGBoost adapter from {source}: {error}"
            ) from error
        instance._estimator = estimator
        instance._feature_columns = tuple(metadata["feature_columns"])
        instance._training_fingerprint = metadata["training_fingerprint"]
        instance._best_iteration = metadata["best_iteration"]
        instance.last_fit_report = EstimatorFitReport(
            training_rows=int(metadata["training_rows"]),
            validation_rows=int(metadata["validation_rows"]),
            feature_count=len(instance._feature_columns),
            training_fingerprint=instance._training_fingerprint,
            validation_fingerprint=metadata["validation_fingerprint"],
            best_iteration=instance._best_iteration,
        )
        return instance

    def _metadata_payload(self) -> dict[str, object]:
        assert self.last_fit_report is not None
        return {
            "format_version": XGBOOST_ADAPTER_FORMAT_VERSION,
            "adapter_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "model_key": self._model_key_payload(self.model_key),
            "parameters": _json_value(self.parameters),
            "adapter_state": _json_value(self._adapter_state()),
            "feature_columns": list(self._feature_columns),
            "training_fingerprint": self.training_fingerprint,
            "training_rows": self.last_fit_report.training_rows,
            "validation_rows": self.last_fit_report.validation_rows,
            "validation_fingerprint": self.last_fit_report.validation_fingerprint,
            "best_iteration": self._best_iteration,
            "xgboost_version": xgb.__version__,
        }

    @staticmethod
    def _validate_metadata(value: object) -> None:
        if not isinstance(value, dict):
            raise ValueError("Adapter metadata must be an object.")
        required = {
            "format_version",
            "adapter_class",
            "model_key",
            "parameters",
            "adapter_state",
            "feature_columns",
            "training_fingerprint",
            "training_rows",
            "validation_rows",
            "validation_fingerprint",
            "best_iteration",
            "xgboost_version",
        }
        if set(value) != required:
            raise ValueError("Adapter metadata fields are incomplete or unknown.")
        if value["format_version"] not in {"2", XGBOOST_ADAPTER_FORMAT_VERSION}:
            raise ValueError("Adapter metadata format is unsupported.")

    def _adapter_state(self) -> Mapping[str, object]:
        """Return specialized behavior required to reproduce loaded predictions."""
        return {}

    @classmethod
    def _from_persisted_metadata(
        cls,
        key: ModelIdentity,
        parameters: Mapping[str, object],
        adapter_state: object,
    ) -> Self:
        """Reconstruct a specialized adapter from validated native metadata."""
        if adapter_state != {}:
            raise ValueError("Base XGBoost adapter state must be empty.")
        return cls(key, parameters)

    @staticmethod
    def _model_key_payload(value: ModelIdentity) -> dict[str, object]:
        payload: dict[str, object] = {
            "scope": "fold" if isinstance(value, ModelKey) else "production",
            "stage": value.stage.value,
            "family": value.family.value,
            "target_name": value.target_name,
            "horizon": value.horizon,
            "backend": value.backend.value,
            "quantiles": list(value.quantiles),
        }
        if isinstance(value, ModelKey):
            payload["fold_id"] = value.fold_id
        return payload

    @staticmethod
    def _model_key_from_payload(value: object) -> ModelIdentity:
        if not isinstance(value, dict):
            raise ValueError("Native model key metadata must be an object.")
        try:
            scope = str(value.get("scope", "fold"))
            family = ModelFamily(str(value["family"]))
            target_name = str(value["target_name"])
            horizon = int(value["horizon"])
            backend = ModelBackend(str(value["backend"]))
            quantiles = tuple(float(item) for item in value["quantiles"])
            if scope == "fold":
                return ModelKey(
                    stage=ModelStage(str(value["stage"])),
                    family=family,
                    target_name=target_name,
                    horizon=horizon,
                    fold_id=int(value["fold_id"]),
                    backend=backend,
                    quantiles=quantiles,
                )
            if scope == "production":
                from src.models.contracts import ProductionModelKey

                return ProductionModelKey(
                    family=family,
                    target_name=target_name,
                    horizon=horizon,
                    backend=backend,
                    quantiles=quantiles,
                )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Native model key metadata is invalid.") from error
        raise ValueError("Native model identity scope is unsupported.")

    @staticmethod
    def _validated_features(
        value: pd.DataFrame,
        *,
        partition: str,
    ) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame):
            raise TypeError(f"{partition} features must be a pandas DataFrame.")
        if value.empty or not value.index.is_unique or not value.columns.is_unique:
            raise ValueError(
                f"{partition} features must be non-empty with unique index and columns."
            )
        if any(not isinstance(name, str) or not name.strip() for name in value.columns):
            raise ValueError(f"{partition} feature names must be non-blank strings.")
        for name in value.columns:
            series = value[name]
            if not is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
                raise TypeError(f"Feature {name!r} must be numeric or boolean.")
            numeric = series.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.isinf(numeric).any():
                raise ValueError(f"Feature {name!r} cannot contain infinite values.")
        return value

    @classmethod
    def _validated_fit_inputs(
        cls,
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: pd.Series | None,
        *,
        partition: str,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
        features = cls._validated_features(X, partition=partition)
        if not isinstance(y, pd.Series):
            raise TypeError(f"{partition} target must be a pandas Series.")
        if not y.index.equals(features.index) or len(y) != len(features):
            raise ValueError(f"{partition} target must align exactly with features.")
        if not is_numeric_dtype(y.dtype) and not is_bool_dtype(y.dtype):
            raise TypeError(f"{partition} target must be numeric or boolean.")
        target_values = y.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(target_values).all():
            raise ValueError(f"{partition} target must contain finite values.")
        weights = cls._validated_weights(
            sample_weight,
            features.index,
            partition=partition,
        )
        return features, y, weights

    @staticmethod
    def _validated_weights(
        value: pd.Series | None,
        index: pd.Index,
        *,
        partition: str,
    ) -> pd.Series | None:
        if value is None:
            return None
        if not isinstance(value, pd.Series):
            raise TypeError(f"{partition} sample_weight must be a pandas Series.")
        if not value.index.equals(index) or len(value) != len(index):
            raise ValueError(
                f"{partition} sample_weight must align exactly with features."
            )
        weights = value.to_numpy(dtype=np.float64, na_value=np.nan)
        if (
            not np.isfinite(weights).all()
            or (weights < 0.0).any()
            or not (weights > 0.0).any()
        ):
            raise ValueError(
                f"{partition} sample_weight must be finite, non-negative, "
                "and contain a positive value."
            )
        return value

    @staticmethod
    def _input_fingerprints(
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: pd.Series | None,
        validation: tuple[pd.DataFrame, pd.Series, pd.Series | None] | None,
    ) -> dict[str, str]:
        values = {
            "training": fingerprint({"X": X, "y": y, "sample_weight": sample_weight})
        }
        if validation is not None:
            values["validation"] = fingerprint(
                {
                    "X": validation[0],
                    "y": validation[1],
                    "sample_weight": validation[2],
                }
            )
        return values

    @classmethod
    def _assert_inputs_unchanged(
        cls,
        expected: Mapping[str, str],
        X: pd.DataFrame,
        y: pd.Series,
        sample_weight: pd.Series | None,
        validation: tuple[pd.DataFrame, pd.Series, pd.Series | None] | None,
    ) -> None:
        observed = cls._input_fingerprints(X, y, sample_weight, validation)
        if dict(expected) != observed:
            raise ModelTrainingError("XGBoost fitting mutated caller-owned inputs.")

    @staticmethod
    def _resolved_best_iteration(estimator: xgb.XGBModel) -> int | None:
        try:
            value = estimator.best_iteration
        except (AttributeError, xgb.core.XGBoostError):
            return None
        return int(value) if value is not None else None

    def _require_fitted(self) -> None:
        if self._estimator is None:
            raise ModelTrainingError("Estimator adapter is not fitted.")

    @staticmethod
    def _model_path(path: PathLikeValue) -> Path:
        destination = Path(path).expanduser().resolve()
        if destination.suffix.lower() not in _SUPPORTED_SUFFIXES:
            raise ValueError("Native XGBoost model path must end in .json or .ubj.")
        return destination

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)
