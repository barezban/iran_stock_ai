"""Portable, fingerprinted request contract for standalone model evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from .contracts import EvaluationInputBundle
from .persistence.codec import decode_input_bundle, encode_input_bundle


EVALUATION_REQUEST_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class ModelEvaluationRequest:
    """Explicit inputs required to reproduce one standalone evaluation run."""

    inputs: EvaluationInputBundle
    diagnostic_context_reference: ArtifactReference
    schema_version: str = EVALUATION_REQUEST_SCHEMA_VERSION
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, EvaluationInputBundle):
            raise TypeError("inputs must be EvaluationInputBundle.")
        context = self.diagnostic_context_reference
        if (
            not isinstance(context, ArtifactReference)
            or context.stage is not ArtifactStage.FEATURES
        ):
            raise ValueError(
                "diagnostic_context_reference must identify a feature artifact."
            )
        if (
            not isinstance(self.schema_version, str)
            or self.schema_version != EVALUATION_REQUEST_SCHEMA_VERSION
        ):
            raise ValueError(
                "schema_version must match the supported evaluation-request schema."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "schema_version": self.schema_version,
                    "inputs": self.inputs.data_fingerprint,
                    "diagnostic_context": context.artifact_id,
                }
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible request data."""
        return {
            "schema_version": self.schema_version,
            "inputs": encode_input_bundle(self.inputs),
            "diagnostic_context_reference": (
                self.diagnostic_context_reference.to_dict()
            ),
            "data_fingerprint": self.data_fingerprint,
        }

    def to_json(self) -> str:
        """Serialize the request without losing artifact lineage."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ModelEvaluationRequest:
        """Decode and fully revalidate one request mapping."""
        try:
            raw_context = value["diagnostic_context_reference"]
            if not isinstance(raw_context, Mapping) or any(
                not isinstance(key, str) for key in raw_context
            ):
                raise TypeError
            result = cls(
                inputs=decode_input_bundle(value["inputs"]),
                diagnostic_context_reference=ArtifactReference(
                    **cast(dict[str, Any], dict(raw_context))
                ),
                schema_version=str(value["schema_version"]),
            )
            if value.get("data_fingerprint") != result.data_fingerprint:
                raise ArtifactContractError(
                    "Evaluation-request fingerprint is inconsistent."
                )
            return result
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Evaluation-request JSON is invalid."
            ) from error

    @classmethod
    def from_json(cls, payload: str) -> ModelEvaluationRequest:
        """Decode a JSON request and reject non-object roots."""
        if not isinstance(payload, str):
            raise TypeError("payload must be a string.")
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ArtifactContractError(
                "Evaluation-request file is not valid JSON."
            ) from error
        if not isinstance(value, dict):
            raise ArtifactContractError(
                "Evaluation-request JSON root must be an object."
            )
        return cls.from_dict(value)

    @classmethod
    def read(cls, path: str | Path) -> ModelEvaluationRequest:
        """Read and validate one UTF-8 evaluation-request file."""
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Evaluation request does not exist: {source}")
        return cls.from_json(source.read_text(encoding="utf-8"))


__all__ = [
    "EVALUATION_REQUEST_SCHEMA_VERSION",
    "ModelEvaluationRequest",
]
