"""Immutable evidence and results for fold-independent production fits."""

from __future__ import annotations

import re
import math
from collections.abc import Mapping as MappingABC
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.models.estimators import EstimatorFitReport

from src.models.contracts import ModelFamily
from .contracts import ProductionModelKey, ProductionModelReference


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _date(value: object, name: str) -> pd.Timestamp:
    try:
        result = pd.Timestamp(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(result) or result.tz is not None or result != result.normalize():
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return result


def _fit_to_dict(value: EstimatorFitReport) -> dict[str, object]:
    return {
        "training_rows": value.training_rows,
        "validation_rows": value.validation_rows,
        "feature_count": value.feature_count,
        "training_fingerprint": value.training_fingerprint,
        "validation_fingerprint": value.validation_fingerprint,
        "best_iteration": value.best_iteration,
    }


def _integer(value: object, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    return value


def _fit_from_dict(value: Mapping[str, object]) -> EstimatorFitReport:
    try:
        return EstimatorFitReport(
            training_rows=_integer(value["training_rows"], "training_rows"),
            validation_rows=_integer(value["validation_rows"], "validation_rows"),
            feature_count=_integer(value["feature_count"], "feature_count"),
            training_fingerprint=str(value["training_fingerprint"]),
            validation_fingerprint=(
                str(value["validation_fingerprint"])
                if value["validation_fingerprint"] is not None
                else None
            ),
            best_iteration=(
                _integer(value["best_iteration"], "best_iteration")
                if value["best_iteration"] is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Production fit evidence is invalid.") from error


def _parameter_value(value: object) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_parameter_value(item) for item in value)
    raise TypeError("Production estimator parameters must be finite JSON values.")


def _parameters(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, MappingABC) or not value:
        raise ValueError("selected_parameters must be a non-empty mapping.")
    normalized = {
        str(name).strip(): _parameter_value(item)
        for name, item in sorted(value.items(), key=lambda pair: str(pair[0]))
    }
    if any(not name for name in normalized):
        raise ValueError("Estimator parameter names cannot be blank.")
    rounds = normalized.get("n_estimators")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds <= 0:
        raise ValueError("Production parameters require positive n_estimators.")
    if "early_stopping_rounds" in normalized:
        raise ValueError("Production parameters cannot contain early_stopping_rounds.")
    return MappingProxyType(normalized)


def _json_value(value: object) -> object:
    if isinstance(value, MappingABC):
        return {str(name): _json_value(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class ProductionModelFitReport:
    """DataFrame-free audit for one persisted production estimator."""

    key: ProductionModelKey
    fit: EstimatorFitReport
    observation_fingerprint: str
    training_spec_fingerprint: str
    parameter_fingerprint: str
    selected_parameters: Mapping[str, object]
    feature_schema_fingerprint: str
    training_start: pd.Timestamp | str
    training_cutoff: pd.Timestamp | str
    mature_rows: int
    base_training_rows: int
    calibration_rows: int = 0
    calibration_split_fingerprint: str | None = None
    calibration_observation_fingerprint: str | None = None
    calibrator_fingerprint: str | None = None
    base_training_end: pd.Timestamp | str | None = None
    calibration_start: pd.Timestamp | str | None = None
    calibration_end: pd.Timestamp | str | None = None
    ranking_groups: int = 0
    ranking_group_fingerprint: str | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if not isinstance(self.fit, EstimatorFitReport):
            raise TypeError("fit must be EstimatorFitReport.")
        for name in (
            "observation_fingerprint",
            "training_spec_fingerprint",
            "parameter_fingerprint",
            "feature_schema_fingerprint",
        ):
            object.__setattr__(self, name, _sha256(getattr(self, name), name))
        parameters = _parameters(self.selected_parameters)
        start = _date(self.training_start, "training_start")
        cutoff = _date(self.training_cutoff, "training_cutoff")
        if start > cutoff:
            raise ValueError("training_start cannot follow training_cutoff.")
        for name in (
            "mature_rows",
            "base_training_rows",
            "calibration_rows",
            "ranking_groups",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.mature_rows <= 0 or self.base_training_rows != self.fit.training_rows:
            raise ValueError("Production fit row accounting is inconsistent.")
        if self.fit.validation_rows != 0 or self.fit.validation_fingerprint is not None:
            raise ValueError("Production estimators cannot use a validation fold.")
        calibration_split = self.calibration_split_fingerprint
        calibration_observation = self.calibration_observation_fingerprint
        calibrator = self.calibrator_fingerprint
        base_end = self.base_training_end
        calibration_start = self.calibration_start
        calibration_end = self.calibration_end
        ranking_fingerprint = self.ranking_group_fingerprint
        if self.key.family is ModelFamily.CLASSIFICATION:
            if (
                self.base_training_rows + self.calibration_rows != self.mature_rows
                or self.calibration_rows <= 0
                or calibration_split is None
                or calibration_observation is None
                or calibrator is None
                or base_end is None
                or calibration_start is None
                or calibration_end is None
                or self.ranking_groups != 0
                or ranking_fingerprint is not None
            ):
                raise ValueError("Classifier production fit evidence is incomplete.")
            calibration_split = _sha256(calibration_split, "calibration_split_fingerprint")
            calibration_observation = _sha256(
                calibration_observation,
                "calibration_observation_fingerprint",
            )
            calibrator = _sha256(calibrator, "calibrator_fingerprint")
            base_end = _date(base_end, "base_training_end")
            calibration_start = _date(calibration_start, "calibration_start")
            calibration_end = _date(calibration_end, "calibration_end")
            if not start <= base_end < calibration_start <= calibration_end <= cutoff:
                raise ValueError(
                    "Classifier base/calibration dates violate temporal chronology."
                )
        elif self.key.family is ModelFamily.RANKING:
            if (
                self.base_training_rows != self.mature_rows
                or self.calibration_rows != 0
                or calibration_split is not None
                or calibration_observation is not None
                or calibrator is not None
                or base_end is not None
                or calibration_start is not None
                or calibration_end is not None
                or self.ranking_groups <= 0
                or ranking_fingerprint is None
            ):
                raise ValueError("Ranking production fit evidence is incomplete.")
            ranking_fingerprint = _sha256(
                ranking_fingerprint,
                "ranking_group_fingerprint",
            )
        elif (
            self.base_training_rows != self.mature_rows
            or self.calibration_rows != 0
            or calibration_split is not None
            or calibration_observation is not None
            or calibrator is not None
            or base_end is not None
            or calibration_start is not None
            or calibration_end is not None
            or self.ranking_groups != 0
            or ranking_fingerprint is not None
        ):
            raise ValueError("Quantile production fit evidence is inconsistent.")
        object.__setattr__(self, "training_start", start)
        object.__setattr__(self, "training_cutoff", cutoff)
        object.__setattr__(self, "calibration_split_fingerprint", calibration_split)
        object.__setattr__(
            self,
            "calibration_observation_fingerprint",
            calibration_observation,
        )
        object.__setattr__(self, "calibrator_fingerprint", calibrator)
        object.__setattr__(self, "base_training_end", base_end)
        object.__setattr__(self, "calibration_start", calibration_start)
        object.__setattr__(self, "calibration_end", calibration_end)
        object.__setattr__(self, "ranking_group_fingerprint", ranking_fingerprint)
        object.__setattr__(self, "selected_parameters", parameters)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(self.to_dict(include_data_fingerprint=False)),
        )

    def to_dict(self, *, include_data_fingerprint: bool = True) -> dict[str, object]:
        """Return deterministic JSON-compatible fit evidence."""
        value: dict[str, object] = {
            "key_fingerprint": self.key.data_fingerprint,
            "fit": _fit_to_dict(self.fit),
            "observation_fingerprint": self.observation_fingerprint,
            "training_spec_fingerprint": self.training_spec_fingerprint,
            "parameter_fingerprint": self.parameter_fingerprint,
            "selected_parameters": _json_value(self.selected_parameters),
            "feature_schema_fingerprint": self.feature_schema_fingerprint,
            "training_start": pd.Timestamp(self.training_start).isoformat(),
            "training_cutoff": pd.Timestamp(self.training_cutoff).isoformat(),
            "mature_rows": self.mature_rows,
            "base_training_rows": self.base_training_rows,
            "calibration_rows": self.calibration_rows,
            "calibration_split_fingerprint": self.calibration_split_fingerprint,
            "calibration_observation_fingerprint": (
                self.calibration_observation_fingerprint
            ),
            "calibrator_fingerprint": self.calibrator_fingerprint,
            "base_training_end": (
                pd.Timestamp(self.base_training_end).isoformat()
                if self.base_training_end is not None
                else None
            ),
            "calibration_start": (
                pd.Timestamp(self.calibration_start).isoformat()
                if self.calibration_start is not None
                else None
            ),
            "calibration_end": (
                pd.Timestamp(self.calibration_end).isoformat()
                if self.calibration_end is not None
                else None
            ),
            "ranking_groups": self.ranking_groups,
            "ranking_group_fingerprint": self.ranking_group_fingerprint,
        }
        if include_data_fingerprint:
            value["data_fingerprint"] = self.data_fingerprint
        return value

    @classmethod
    def from_dict(
        cls,
        value: Mapping[str, object],
        *,
        key: ProductionModelKey,
    ) -> ProductionModelFitReport:
        """Parse persisted evidence while binding it to an external model key."""
        try:
            expected = str(value["data_fingerprint"])
            report = cls(
                key=key,
                fit=_fit_from_dict(value["fit"]),  # type: ignore[arg-type]
                observation_fingerprint=str(value["observation_fingerprint"]),
                training_spec_fingerprint=str(value["training_spec_fingerprint"]),
                parameter_fingerprint=str(value["parameter_fingerprint"]),
                selected_parameters=value["selected_parameters"],  # type: ignore[arg-type]
                feature_schema_fingerprint=str(value["feature_schema_fingerprint"]),
                training_start=str(value["training_start"]),
                training_cutoff=str(value["training_cutoff"]),
                mature_rows=_integer(value["mature_rows"], "mature_rows"),
                base_training_rows=_integer(
                    value["base_training_rows"], "base_training_rows"
                ),
                calibration_rows=_integer(
                    value["calibration_rows"], "calibration_rows"
                ),
                calibration_split_fingerprint=(
                    str(value["calibration_split_fingerprint"])
                    if value["calibration_split_fingerprint"] is not None
                    else None
                ),
                calibration_observation_fingerprint=(
                    str(value["calibration_observation_fingerprint"])
                    if value["calibration_observation_fingerprint"] is not None
                    else None
                ),
                calibrator_fingerprint=(
                    str(value["calibrator_fingerprint"])
                    if value["calibrator_fingerprint"] is not None
                    else None
                ),
                base_training_end=(
                    str(value["base_training_end"])
                    if value["base_training_end"] is not None
                    else None
                ),
                calibration_start=(
                    str(value["calibration_start"])
                    if value["calibration_start"] is not None
                    else None
                ),
                calibration_end=(
                    str(value["calibration_end"])
                    if value["calibration_end"] is not None
                    else None
                ),
                ranking_groups=_integer(value["ranking_groups"], "ranking_groups"),
                ranking_group_fingerprint=(
                    str(value["ranking_group_fingerprint"])
                    if value["ranking_group_fingerprint"] is not None
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Production fit evidence is invalid.") from error
        if value.get("key_fingerprint") != key.data_fingerprint or report.data_fingerprint != expected:
            raise ArtifactContractError("Production fit evidence identity is invalid.")
        return report

    @property
    def selected_parameters_fingerprint(self) -> str:
        """Return the exact persisted estimator-parameter identity."""
        return fingerprint(dict(self.selected_parameters))


@dataclass(frozen=True, slots=True)
class ProductionModelFitResult:
    """Lightweight outcome of one successful production fit and publication."""

    reference: ProductionModelReference
    report: ProductionModelFitReport
    reused: bool

    def __post_init__(self) -> None:
        if not isinstance(self.reference, ProductionModelReference):
            raise TypeError("reference must be ProductionModelReference.")
        if not isinstance(self.report, ProductionModelFitReport):
            raise TypeError("report must be ProductionModelFitReport.")
        if (
            self.reference.key != self.report.key
            or self.reference.training_spec_fingerprint
            != self.report.training_spec_fingerprint
            or self.reference.parameter_fingerprint
            != self.report.parameter_fingerprint
            or self.reference.feature_schema_fingerprint
            != self.report.feature_schema_fingerprint
            or self.reference.training_cutoff != self.report.training_cutoff
        ):
            raise ValueError("Production model reference and fit report differ.")
        if not isinstance(self.reused, bool):
            raise TypeError("reused must be boolean.")


__all__ = ["ProductionModelFitReport", "ProductionModelFitResult"]
