"""Portable JSON request for a standalone production refit command."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.targets import TargetDatasetReference

from .refit import ProductionRefitRequest


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ArtifactContractError(f"{name} must be a JSON object.")
    return cast(Mapping[str, object], value)


def _artifact(value: object) -> ArtifactReference:
    return ArtifactReference(**cast(dict[str, Any], dict(_mapping(value, "artifact reference"))))


@dataclass(frozen=True, slots=True)
class ProductionRefitExecutionRequest:
    """Standalone, fingerprinted request containing only explicit artifacts."""

    request: ProductionRefitRequest
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.request, ProductionRefitRequest):
            raise TypeError("request must be ProductionRefitRequest.")
        if self.request.promotion is not None:
            raise ArtifactContractError(
                "Standalone refitting cannot include promotion; use the promotion CLI."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint({"production_refit_request": self.request.data_fingerprint}),
        )

    def to_dict(self) -> dict[str, object]:
        value = self.request
        return {
            "as_of_date": value.as_of_date.isoformat(),
            "feature_reference": value.feature_reference.to_dict(),
            "target_reference": value.target_reference.to_dict(),
            "evaluation_reference": {
                "reference": value.evaluation_reference.reference.to_dict(),
                "evaluation_fingerprint": value.evaluation_reference.evaluation_fingerprint,
                "acceptance_status": value.evaluation_reference.acceptance_status.value,
            },
            "backtest_references": [
                {
                    "key": item.key.to_dict(),
                    "reference": item.reference.to_dict(),
                    "backtest_fingerprint": item.backtest_fingerprint,
                }
                for item in value.backtest_references
            ],
            "request_fingerprint": value.data_fingerprint,
            "data_fingerprint": self.data_fingerprint,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True)

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> ProductionRefitExecutionRequest:
        from src.backtest import BacktestKey, BacktestRunReference
        from src.evaluation import AcceptanceStatus, EvaluationRunReference

        try:
            evaluation = _mapping(value["evaluation_reference"], "evaluation reference")
            backtests = value["backtest_references"]
            if not isinstance(backtests, list):
                raise TypeError("backtest_references must be an array")
            request = ProductionRefitRequest(
                as_of_date=str(value["as_of_date"]),
                feature_reference=_artifact(value["feature_reference"]),
                target_reference=TargetDatasetReference(
                    **cast(dict[str, Any], dict(_mapping(value["target_reference"], "target reference")))
                ),
                evaluation_reference=EvaluationRunReference(
                    reference=_artifact(evaluation["reference"]),
                    evaluation_fingerprint=str(evaluation["evaluation_fingerprint"]),
                    acceptance_status=AcceptanceStatus(str(evaluation["acceptance_status"])),
                ),
                backtest_references=tuple(
                    BacktestRunReference(
                        key=BacktestKey.from_dict(_mapping(raw["key"], "backtest key")),
                        reference=_artifact(raw["reference"]),
                        backtest_fingerprint=str(raw["backtest_fingerprint"]),
                    )
                    for item in backtests
                    for raw in (_mapping(item, "backtest reference"),)
                ),
            )
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Production refit request JSON is invalid.") from error
        result = cls(request)
        if (
            value.get("request_fingerprint") != request.data_fingerprint
            or value.get("data_fingerprint") != result.data_fingerprint
        ):
            raise ArtifactContractError("Production refit request fingerprint is invalid.")
        return result

    @classmethod
    def from_json(cls, payload: str) -> ProductionRefitExecutionRequest:
        try:
            value = json.loads(payload)
        except (TypeError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Production refit request is invalid JSON.") from error
        return cls.from_dict(_mapping(value, "production refit request"))

    @classmethod
    def read(cls, path: str | Path) -> ProductionRefitExecutionRequest:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


__all__ = ["ProductionRefitExecutionRequest"]
