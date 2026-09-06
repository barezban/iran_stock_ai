"""Immutable contracts for persisted trained-model artifacts."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import cast

from src.core.artifacts import ArtifactManifest, ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from ..contracts import ModelBackend, ModelFamily, ModelKey, ModelStage
from ..estimators import EstimatorFitReport, XGBoostEstimatorAdapter
from ..search.contracts import TemporalSearchResult


MODEL_ARTIFACT_SCHEMA_VERSION = "2"
MODEL_ARTIFACT_FORMAT_VERSION = "2"
MODEL_NATIVE_PAYLOAD = "model.ubj"
MODEL_TRAINING_EVIDENCE_PAYLOAD = "training_evidence.json"
MODEL_TRAINING_EVIDENCE_SCHEMA_VERSION = "1"

_SAFE_ATTACHMENT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RESERVED_NAMES = frozenset(
    {
        MODEL_NATIVE_PAYLOAD,
        MODEL_TRAINING_EVIDENCE_PAYLOAD,
        "manifest.json",
        "LATEST.json",
    }
)


class ParameterSelectionSource(StrEnum):
    """Origin of the complete estimator parameter snapshot."""

    FAMILY_DEFAULTS = "family_defaults"
    TEMPORAL_SEARCH = "temporal_search"


def _sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _json_scalar(value: object, name: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must contain finite numbers.")
        return value
    if isinstance(value, (tuple, list)):
        return tuple(_json_scalar(item, name) for item in value)
    raise TypeError(f"{name} must contain JSON-compatible parameter values.")


def _parameters(value: Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or not value:
        raise ValueError("selected_parameters must be a non-empty mapping.")
    normalized: dict[str, object] = {}
    for raw_name, raw_value in sorted(value.items(), key=lambda item: str(item[0])):
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError("Estimator parameter names must be non-blank strings.")
        name = raw_name.strip()
        if name in normalized:
            raise ValueError("Estimator parameter names must be unique.")
        normalized[name] = _json_scalar(raw_value, "selected_parameters")
    return MappingProxyType(normalized)


def _json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    return value


def _model_key_to_dict(value: ModelKey) -> dict[str, object]:
    return {
        "stage": value.stage.value,
        "family": value.family.value,
        "target_name": value.target_name,
        "horizon": value.horizon,
        "fold_id": value.fold_id,
        "backend": value.backend.value,
        "quantiles": list(value.quantiles),
    }


def _model_key_from_dict(value: Mapping[str, object]) -> ModelKey:
    try:
        return ModelKey(
            stage=ModelStage(str(value["stage"])),
            family=ModelFamily(str(value["family"])),
            target_name=str(value["target_name"]),
            horizon=int(cast(int, value["horizon"])),
            fold_id=int(cast(int, value["fold_id"])),
            backend=ModelBackend(str(value["backend"])),
            quantiles=tuple(
                float(cast(float, item))
                for item in cast(list[object], value["quantiles"])
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError(
            "Training evidence contains an invalid model key."
        ) from error


@dataclass(frozen=True, slots=True)
class FoldTrainingEvidence:
    """Self-contained parameter, fit, and inner-search audit for one fold model."""

    key: ModelKey
    training_spec_fingerprint: str
    dataset_fingerprint: str
    configuration_fingerprint: str
    selected_parameters: Mapping[str, object]
    fit_report: EstimatorFitReport
    selection_source: ParameterSelectionSource
    temporal_search: TemporalSearchResult | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelKey):
            raise TypeError("key must be ModelKey.")
        specification = _sha256(
            self.training_spec_fingerprint,
            "training_spec_fingerprint",
        )
        dataset = _sha256(self.dataset_fingerprint, "dataset_fingerprint")
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        parameters = _parameters(self.selected_parameters)
        if not isinstance(self.fit_report, EstimatorFitReport):
            raise TypeError("fit_report must be EstimatorFitReport.")
        try:
            source = ParameterSelectionSource(self.selection_source)
        except (TypeError, ValueError) as error:
            raise ValueError("selection_source is unsupported.") from error
        search = self.temporal_search
        if source is ParameterSelectionSource.TEMPORAL_SEARCH:
            if not isinstance(search, TemporalSearchResult):
                raise ValueError(
                    "Temporal-search parameter selection requires its full result."
                )
            if search.key != self.key or search.dataset_fingerprint != dataset:
                raise ValueError(
                    "Temporal-search identity differs from the fitted model evidence."
                )
            if any(
                name not in parameters or parameters[name] != value
                for name, value in search.best_parameter_overrides.items()
            ):
                raise ValueError(
                    "Selected parameters do not contain the winning search overrides."
                )
        elif search is not None:
            raise ValueError(
                "Default parameter selection cannot contain temporal-search evidence."
            )
        object.__setattr__(self, "training_spec_fingerprint", specification)
        object.__setattr__(self, "dataset_fingerprint", dataset)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "selected_parameters", parameters)
        object.__setattr__(self, "selection_source", source)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "training_spec": specification,
                    "dataset": dataset,
                    "configuration": configuration,
                    "selected_parameters": dict(parameters),
                    "fit_report": {
                        "training_rows": self.fit_report.training_rows,
                        "validation_rows": self.fit_report.validation_rows,
                        "feature_count": self.fit_report.feature_count,
                        "training_fingerprint": (
                            self.fit_report.training_fingerprint
                        ),
                        "validation_fingerprint": (
                            self.fit_report.validation_fingerprint
                        ),
                        "best_iteration": self.fit_report.best_iteration,
                    },
                    "selection_source": source.value,
                    "temporal_search": (
                        search.data_fingerprint if search is not None else None
                    ),
                }
            ),
        )

    @property
    def selected_parameters_fingerprint(self) -> str:
        """Return the exact fingerprint of the persisted complete parameters."""
        return fingerprint(dict(self.selected_parameters))

    @property
    def search_result_fingerprint(self) -> str | None:
        """Return the inner-search identity when search selected the parameters."""
        return (
            self.temporal_search.data_fingerprint
            if self.temporal_search is not None
            else None
        )

    def to_dict(self) -> dict[str, object]:
        """Return a canonical JSON-compatible evidence payload."""
        report = self.fit_report
        return {
            "schema_version": MODEL_TRAINING_EVIDENCE_SCHEMA_VERSION,
            "key": _model_key_to_dict(self.key),
            "training_spec_fingerprint": self.training_spec_fingerprint,
            "dataset_fingerprint": self.dataset_fingerprint,
            "configuration_fingerprint": self.configuration_fingerprint,
            "selected_parameters": _json_value(self.selected_parameters),
            "selected_parameters_fingerprint": (
                self.selected_parameters_fingerprint
            ),
            "fit_report": {
                "training_rows": report.training_rows,
                "validation_rows": report.validation_rows,
                "feature_count": report.feature_count,
                "training_fingerprint": report.training_fingerprint,
                "validation_fingerprint": report.validation_fingerprint,
                "best_iteration": report.best_iteration,
            },
            "selection_source": self.selection_source.value,
            "temporal_search": (
                self.temporal_search.to_dict()
                if self.temporal_search is not None
                else None
            ),
            "search_result_fingerprint": self.search_result_fingerprint,
            "data_fingerprint": self.data_fingerprint,
        }

    def to_json(self) -> str:
        """Serialize the evidence using deterministic UTF-8 JSON."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> FoldTrainingEvidence:
        """Reconstruct and fully validate persisted fold evidence."""
        if not isinstance(value, Mapping):
            raise TypeError("Serialized training evidence must be a mapping.")
        if value.get("schema_version") != MODEL_TRAINING_EVIDENCE_SCHEMA_VERSION:
            raise ArtifactContractError("Training-evidence schema is unsupported.")
        try:
            raw_report = cast(Mapping[str, object], value["fit_report"])
            raw_search = value.get("temporal_search")
            result = cls(
                key=_model_key_from_dict(
                    cast(Mapping[str, object], value["key"])
                ),
                training_spec_fingerprint=str(
                    value["training_spec_fingerprint"]
                ),
                dataset_fingerprint=str(value["dataset_fingerprint"]),
                configuration_fingerprint=str(
                    value["configuration_fingerprint"]
                ),
                selected_parameters=cast(
                    Mapping[str, object], value["selected_parameters"]
                ),
                fit_report=EstimatorFitReport(
                    training_rows=int(cast(int, raw_report["training_rows"])),
                    validation_rows=int(
                        cast(int, raw_report["validation_rows"])
                    ),
                    feature_count=int(cast(int, raw_report["feature_count"])),
                    training_fingerprint=str(
                        raw_report["training_fingerprint"]
                    ),
                    validation_fingerprint=(
                        None
                        if raw_report.get("validation_fingerprint") is None
                        else str(raw_report["validation_fingerprint"])
                    ),
                    best_iteration=(
                        None
                        if raw_report.get("best_iteration") is None
                        else int(cast(int, raw_report["best_iteration"]))
                    ),
                ),
                selection_source=ParameterSelectionSource(
                    str(value["selection_source"])
                ),
                temporal_search=(
                    None
                    if raw_search is None
                    else TemporalSearchResult.from_dict(
                        cast(Mapping[str, object], raw_search)
                    )
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Serialized fold-training evidence is invalid."
            ) from error
        if (
            value.get("selected_parameters_fingerprint")
            != result.selected_parameters_fingerprint
            or value.get("search_result_fingerprint")
            != result.search_result_fingerprint
            or value.get("data_fingerprint") != result.data_fingerprint
        ):
            raise ArtifactContractError(
                "Fold-training evidence fingerprint is inconsistent."
            )
        return result

    @classmethod
    def from_json(cls, payload: str) -> FoldTrainingEvidence:
        """Parse a JSON evidence payload without accepting non-object roots."""
        try:
            value = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Training-evidence JSON is invalid.") from error
        if not isinstance(value, dict):
            raise ArtifactContractError("Training-evidence JSON must be an object.")
        return cls.from_dict(value)


@dataclass(frozen=True, slots=True)
class ModelArtifactAttachment:
    """One immutable, checksum-protected auxiliary model payload.

    Attachments are intentionally opaque to the persistence layer.  A later
    classifier trainer can therefore publish an isotonic calibrator without
    coupling this generic artifact contract to a particular serializer.
    """

    name: str
    payload: bytes
    media_type: str = "application/octet-stream"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("attachment name must be a string.")
        name = self.name.strip()
        if not _SAFE_ATTACHMENT_NAME.fullmatch(name) or name in _RESERVED_NAMES:
            raise ValueError("attachment name must be a safe, non-reserved file name.")
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ValueError("attachment payload must be non-empty bytes.")
        if not isinstance(self.media_type, str) or not self.media_type.strip():
            raise ValueError("attachment media_type cannot be blank.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "media_type", self.media_type.strip())


@dataclass(frozen=True, slots=True)
class ModelArtifactWriteResult:
    """Result of atomically publishing one trained-model generation."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: ArtifactReference
    reused: bool
    training_evidence: FoldTrainingEvidence


@dataclass(frozen=True, slots=True)
class ModelArtifactBundle:
    """A validated native adapter and its persisted artifact metadata."""

    adapter: XGBoostEstimatorAdapter
    reference: ArtifactReference
    manifest: ArtifactManifest
    training_evidence: FoldTrainingEvidence
    attachments: Mapping[str, bytes] = field(default_factory=dict)
    attachment_media_types: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.adapter, XGBoostEstimatorAdapter):
            raise TypeError("adapter must be XGBoostEstimatorAdapter.")
        if not isinstance(self.reference, ArtifactReference):
            raise TypeError("reference must be ArtifactReference.")
        if not isinstance(self.manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        if not isinstance(self.training_evidence, FoldTrainingEvidence):
            raise TypeError("training_evidence must be FoldTrainingEvidence.")
        attachments = dict(self.attachments)
        media_types = dict(self.attachment_media_types)
        if set(attachments) != set(media_types):
            raise ValueError("Every attachment must have one media type.")
        if any(not isinstance(value, bytes) for value in attachments.values()):
            raise TypeError("Loaded attachment values must be bytes.")
        object.__setattr__(self, "attachments", MappingProxyType(attachments))
        object.__setattr__(
            self,
            "attachment_media_types",
            MappingProxyType(media_types),
        )
