"""Deterministic isotonic calibration contracts and inference wrapper."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint

from ..configuration import IsotonicCalibrationConfig
from ..contracts import ModelIdentity, ModelKey
from .estimator import BinaryXGBoostClassifierAdapter


ISOTONIC_CALIBRATION_FORMAT_VERSION = "1"
ISOTONIC_CALIBRATOR_ATTACHMENT = "isotonic-calibrator.json"


def _sha256(value: str, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a SHA-256 fingerprint.")
    return value


def _probabilities(value: object, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be numeric probabilities.") from error
    if (
        array.ndim != 1
        or not len(array)
        or not np.isfinite(array).all()
        or ((array < 0.0) | (array > 1.0)).any()
    ):
        raise ValueError(f"{name} must be a finite non-empty vector in [0, 1].")
    return array


def _binary(value: object, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be binary numeric values.") from error
    if (
        array.ndim != 1
        or not len(array)
        or not np.isfinite(array).all()
        or not np.isin(array, (0.0, 1.0)).all()
    ):
        raise ValueError(f"{name} must contain only finite zero/one values.")
    return array.astype(np.int8, copy=False)


@dataclass(frozen=True, slots=True)
class IsotonicCalibrationModel:
    """Portable interpolation thresholds fitted by sklearn isotonic regression."""

    model_key_fingerprint: str
    source_validation_fingerprint: str
    calibration_data_fingerprint: str
    configuration_fingerprint: str
    x_thresholds: tuple[float, ...]
    y_thresholds: tuple[float, ...]
    samples: int
    positives: int
    negatives: int
    out_of_bounds: str = "clip"
    format_version: str = ISOTONIC_CALIBRATION_FORMAT_VERSION
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        for name in (
            "model_key_fingerprint",
            "source_validation_fingerprint",
            "calibration_data_fingerprint",
            "configuration_fingerprint",
        ):
            object.__setattr__(self, name, _sha256(getattr(self, name), name))
        x_values = tuple(float(value) for value in self.x_thresholds)
        y_values = tuple(float(value) for value in self.y_thresholds)
        if (
            len(x_values) < 1
            or len(x_values) != len(y_values)
            or any(not math.isfinite(value) for value in (*x_values, *y_values))
            or any(left >= right for left, right in zip(x_values, x_values[1:]))
            or any(left > right for left, right in zip(y_values, y_values[1:]))
            or any(not 0.0 <= value <= 1.0 for value in (*x_values, *y_values))
        ):
            raise ValueError(
                "Isotonic thresholds must be finite and monotonic in [0, 1]."
            )
        for name in ("samples", "positives", "negatives"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.positives + self.negatives != self.samples:
            raise ValueError("Calibration class counts must equal samples.")
        if self.out_of_bounds != "clip":
            raise ValueError("Only clipped isotonic extrapolation is supported.")
        if self.format_version != ISOTONIC_CALIBRATION_FORMAT_VERSION:
            raise ValueError("Isotonic calibration format is unsupported.")
        object.__setattr__(self, "x_thresholds", x_values)
        object.__setattr__(self, "y_thresholds", y_values)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(self.to_dict(include_data_fingerprint=False)),
        )

    @classmethod
    def fit(
        cls,
        raw_probability: object,
        target: object,
        *,
        model_key: ModelIdentity,
        source_validation_fingerprint: str,
        config: IsotonicCalibrationConfig,
    ) -> IsotonicCalibrationModel:
        """Fit sklearn isotonic regression after enforcing sufficiency limits."""
        if not isinstance(model_key, ModelIdentity):
            raise TypeError("model_key must satisfy the model identity contract.")
        if not isinstance(config, IsotonicCalibrationConfig):
            raise TypeError("config must be IsotonicCalibrationConfig.")
        probability = _probabilities(raw_probability, name="raw_probability")
        binary = _binary(target, name="target")
        if len(probability) != len(binary):
            raise ValueError("Calibration probabilities and targets must align.")
        positives = int(binary.sum())
        negatives = len(binary) - positives
        if (
            len(binary) < config.minimum_samples
            or positives < config.minimum_positives
            or negatives < config.minimum_negatives
        ):
            raise ValueError(
                "Validation data does not satisfy isotonic calibration sample limits."
            )
        estimator = IsotonicRegression(
            y_min=0.0,
            y_max=1.0,
            increasing=True,
            out_of_bounds=config.out_of_bounds,
        ).fit(probability, binary)
        return cls(
            model_key_fingerprint=model_key.data_fingerprint,
            source_validation_fingerprint=source_validation_fingerprint,
            calibration_data_fingerprint=fingerprint(
                {
                    "raw_probability": fingerprint(probability),
                    "target": fingerprint(binary),
                }
            ),
            configuration_fingerprint=configuration_fingerprint(config),
            x_thresholds=tuple(float(value) for value in estimator.X_thresholds_),
            y_thresholds=tuple(float(value) for value in estimator.y_thresholds_),
            samples=len(binary),
            positives=positives,
            negatives=negatives,
            out_of_bounds=config.out_of_bounds,
        )

    def predict(self, raw_probability: object) -> np.ndarray:
        """Apply the persisted piecewise-linear isotonic mapping."""
        probability = _probabilities(raw_probability, name="raw_probability")
        calibrated = np.interp(
            probability,
            np.asarray(self.x_thresholds),
            np.asarray(self.y_thresholds),
        )
        if (
            not np.isfinite(calibrated).all()
            or ((calibrated < 0.0) | (calibrated > 1.0)).any()
        ):
            raise ValueError("Isotonic calibration produced invalid probabilities.")
        return calibrated

    def to_dict(self, *, include_data_fingerprint: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "format_version": self.format_version,
            "model_key_fingerprint": self.model_key_fingerprint,
            "source_validation_fingerprint": self.source_validation_fingerprint,
            "calibration_data_fingerprint": self.calibration_data_fingerprint,
            "configuration_fingerprint": self.configuration_fingerprint,
            "x_thresholds": list(self.x_thresholds),
            "y_thresholds": list(self.y_thresholds),
            "samples": self.samples,
            "positives": self.positives,
            "negatives": self.negatives,
            "out_of_bounds": self.out_of_bounds,
        }
        if include_data_fingerprint:
            payload["data_fingerprint"] = self.data_fingerprint
        return payload

    def to_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls, payload: bytes) -> IsotonicCalibrationModel:
        if not isinstance(payload, bytes) or not payload:
            raise ValueError("Calibration payload must be non-empty bytes.")
        try:
            values = json.loads(payload.decode("utf-8"))
            if not isinstance(values, dict):
                raise TypeError
            expected_fingerprint = values.pop("data_fingerprint")
            value = cls(**values)
        except (
            KeyError,
            TypeError,
            ValueError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as error:
            raise ValueError("Isotonic calibration payload is invalid.") from error
        if value.data_fingerprint != expected_fingerprint:
            raise ValueError("Isotonic calibration identity is invalid.")
        return value


@dataclass(frozen=True, slots=True)
class CalibratedBinaryClassifier:
    """Inference object combining one native classifier and isotonic mapping."""

    adapter: BinaryXGBoostClassifierAdapter
    calibrator: IsotonicCalibrationModel

    def __post_init__(self) -> None:
        if not isinstance(self.adapter, BinaryXGBoostClassifierAdapter):
            raise TypeError("adapter must be BinaryXGBoostClassifierAdapter.")
        if not isinstance(self.calibrator, IsotonicCalibrationModel):
            raise TypeError("calibrator must be IsotonicCalibrationModel.")
        if (
            self.calibrator.model_key_fingerprint
            != self.adapter.model_key.data_fingerprint
        ):
            raise ValueError("Classifier and isotonic calibrator identities differ.")
        report = self.adapter.last_fit_report
        if report is None:
            raise ValueError("Classifier has no completed fit report.")
        historical_mismatch = isinstance(self.adapter.model_key, ModelKey) and (
            report.validation_fingerprint
            != self.calibrator.source_validation_fingerprint
        )
        production_mismatch = not isinstance(
            self.adapter.model_key, ModelKey
        ) and (report.validation_rows != 0 or report.validation_fingerprint is not None)
        if historical_mismatch or production_mismatch:
            raise ValueError(
                "Calibrator validation lineage differs from the classifier."
            )

    def predict_raw_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.adapter.predict_probability(X)

    def predict_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict(self.predict_raw_probability(X))

    def predict(self, X: pd.DataFrame, *, threshold: float = 0.5) -> np.ndarray:
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0.0 < float(threshold) < 1.0
        ):
            raise ValueError("threshold must lie strictly between zero and one.")
        return (self.predict_probability(X) >= float(threshold)).astype(np.int8)
