"""Immutable identities, lineage inputs, and lightweight backtest results."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import pandas as pd

from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.evaluation import (
    AcceptanceStatus,
    EvaluationRunReference,
)
from src.models.predictions import PredictionPartition


BACKTEST_ARTIFACT_SCHEMA_VERSION = "1"
BACKTEST_PAYLOAD_NAMES = (
    "daily_portfolio",
    "orders",
    "fills",
    "trades",
    "positions",
    "exposures",
    "metrics",
    "diagnostics",
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


def _safe_name(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    normalized = value.strip()
    if not _SAFE_NAME.fullmatch(normalized):
        raise ValueError(f"{name} may contain only letters, digits, '.', '_' and '-'.")
    return normalized


def _positive_integer(value: int, name: str, *, allow_zero: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be {relation}.")
    return value


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        normalized = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if (
        pd.isna(normalized)
        or normalized.tz is not None
        or normalized != normalized.normalize()
    ):
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return normalized


@dataclass(frozen=True, slots=True, order=True)
class BacktestKey:
    """Semantic identity of one horizon-specific held-out portfolio simulation."""

    strategy_name: str
    horizon: int
    partition: PredictionPartition
    fold_ids: tuple[int, ...]
    data_fingerprint: str = field(init=False, compare=False)

    def __post_init__(self) -> None:
        strategy = _safe_name(self.strategy_name, "strategy_name")
        horizon = _positive_integer(self.horizon, "horizon")
        try:
            partition = PredictionPartition(self.partition)
        except (TypeError, ValueError) as error:
            raise ValueError("partition is unsupported.") from error
        folds = tuple(self.fold_ids)
        if (
            not folds
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value < 0
                for value in folds
            )
            or tuple(sorted(set(folds))) != folds
        ):
            raise ValueError(
                "fold_ids must be unique increasing non-negative integers."
            )
        object.__setattr__(self, "strategy_name", strategy)
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "partition", partition)
        object.__setattr__(self, "fold_ids", folds)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "strategy": strategy,
                    "horizon": horizon,
                    "partition": partition.value,
                    "fold_ids": folds,
                }
            ),
        )

    @property
    def name(self) -> str:
        """Return the canonical human-readable key."""
        folds = "-".join(str(value) for value in self.fold_ids)
        return f"{self.strategy_name}:h{self.horizon}:{self.partition.value}:f{folds}"

    @property
    def artifact_name(self) -> str:
        """Return the canonical artifact-manifest name."""
        return f"portfolio_backtest:{self.name}"

    def to_dict(self) -> dict[str, object]:
        """Return a portable, fingerprinted representation of the key."""
        return {
            "strategy_name": self.strategy_name,
            "horizon": self.horizon,
            "partition": self.partition.value,
            "fold_ids": list(self.fold_ids),
            "data_fingerprint": self.data_fingerprint,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> BacktestKey:
        """Decode and validate a portable key representation."""
        try:
            result = cls(
                strategy_name=str(value["strategy_name"]),
                horizon=int(cast(int, value["horizon"])),
                partition=PredictionPartition(str(value["partition"])),
                fold_ids=tuple(cast(list[int], value["fold_ids"])),
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError("Backtest key payload is invalid.") from error
        if value.get("data_fingerprint") != result.data_fingerprint:
            raise ArtifactContractError("Backtest key fingerprint is inconsistent.")
        return result


@dataclass(frozen=True, slots=True)
class BacktestInputBundle:
    """Explicit accepted evaluation and market-data lineage for one simulation."""

    key: BacktestKey
    evaluation_reference: EvaluationRunReference
    processed_market_references: Mapping[str, ArtifactReference]
    diagnostic_context_reference: ArtifactReference
    configuration_fingerprint: str
    benchmark_reference: ArtifactReference | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        evaluation = self.evaluation_reference
        if not isinstance(evaluation, EvaluationRunReference):
            raise TypeError("evaluation_reference must be EvaluationRunReference.")
        if evaluation.acceptance_status is not AcceptanceStatus.PASS:
            raise ArtifactContractError(
                "Portfolio backtesting requires a passed model evaluation."
            )
        markets = dict(self.processed_market_references)
        if not markets:
            raise ValueError("processed_market_references cannot be empty.")
        normalized_markets: dict[str, ArtifactReference] = {}
        for raw_symbol, reference in markets.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError("Market-reference symbols must be non-blank strings.")
            symbol = raw_symbol.strip()
            if (
                not isinstance(reference, ArtifactReference)
                or reference.stage is not ArtifactStage.PROCESSED
            ):
                raise ArtifactContractError(
                    "Every market reference must identify processed data."
                )
            if reference.name != symbol:
                raise ArtifactContractError(
                    "A processed market reference name differs from its symbol key."
                )
            if symbol in normalized_markets:
                raise ValueError(
                    "Processed market symbols cannot collide after normalization."
                )
            normalized_markets[symbol] = reference
        normalized_markets = dict(sorted(normalized_markets.items()))
        market_ids = tuple(value.artifact_id for value in normalized_markets.values())
        if len(market_ids) != len(set(market_ids)):
            raise ArtifactContractError(
                "Processed market references cannot reuse an artifact generation."
            )
        context = self.diagnostic_context_reference
        if (
            not isinstance(context, ArtifactReference)
            or context.stage is not ArtifactStage.FEATURES
        ):
            raise ArtifactContractError(
                "diagnostic_context_reference must identify a feature artifact."
            )
        benchmark = self.benchmark_reference
        if benchmark is not None and (
            not isinstance(benchmark, ArtifactReference)
            or benchmark.stage not in (ArtifactStage.PROCESSED, ArtifactStage.FEATURES)
        ):
            raise ArtifactContractError(
                "benchmark_reference must identify processed or feature data."
            )
        configuration = _sha256(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        object.__setattr__(
            self,
            "processed_market_references",
            MappingProxyType(normalized_markets),
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "evaluation": evaluation.evaluation_fingerprint,
                    "evaluation_artifact": evaluation.reference.artifact_id,
                    "processed_market": tuple(
                        (symbol, reference.artifact_id)
                        for symbol, reference in normalized_markets.items()
                    ),
                    "diagnostic_context": context.artifact_id,
                    "benchmark": (
                        benchmark.artifact_id if benchmark is not None else None
                    ),
                    "configuration": configuration,
                }
            ),
        )

    @property
    def source_artifacts(self) -> tuple[ArtifactReference, ...]:
        """Return canonical direct lineage for a future backtest manifest."""
        values = [
            self.evaluation_reference.reference,
            *self.processed_market_references.values(),
            self.diagnostic_context_reference,
        ]
        if self.benchmark_reference is not None:
            values.append(self.benchmark_reference)
        return tuple(values)

    def to_dict(self) -> dict[str, object]:
        """Return portable explicit lineage for a standalone backtest request."""
        return {
            "key": self.key.to_dict(),
            "evaluation_reference": {
                "reference": self.evaluation_reference.reference.to_dict(),
                "evaluation_fingerprint": (
                    self.evaluation_reference.evaluation_fingerprint
                ),
                "acceptance_status": self.evaluation_reference.acceptance_status.value,
            },
            "processed_market_references": {
                symbol: reference.to_dict()
                for symbol, reference in self.processed_market_references.items()
            },
            "diagnostic_context_reference": (
                self.diagnostic_context_reference.to_dict()
            ),
            "benchmark_reference": (
                None
                if self.benchmark_reference is None
                else self.benchmark_reference.to_dict()
            ),
            "configuration_fingerprint": self.configuration_fingerprint,
            "data_fingerprint": self.data_fingerprint,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> BacktestInputBundle:
        """Decode and validate standalone backtest lineage."""
        try:
            raw_evaluation = cast(
                Mapping[str, object],
                value["evaluation_reference"],
            )
            raw_markets = cast(
                Mapping[str, object],
                value["processed_market_references"],
            )
            raw_benchmark = value.get("benchmark_reference")
            result = cls(
                key=BacktestKey.from_dict(
                    cast(Mapping[str, object], value["key"])
                ),
                evaluation_reference=EvaluationRunReference(
                    reference=ArtifactReference(
                        **cast(dict[str, Any], raw_evaluation["reference"])
                    ),
                    evaluation_fingerprint=str(
                        raw_evaluation["evaluation_fingerprint"]
                    ),
                    acceptance_status=AcceptanceStatus(
                        str(raw_evaluation["acceptance_status"])
                    ),
                ),
                processed_market_references={
                    symbol: ArtifactReference(**cast(dict[str, Any], reference))
                    for symbol, reference in raw_markets.items()
                },
                diagnostic_context_reference=ArtifactReference(
                    **cast(dict[str, Any], value["diagnostic_context_reference"])
                ),
                benchmark_reference=(
                    None
                    if raw_benchmark is None
                    else ArtifactReference(**cast(dict[str, Any], raw_benchmark))
                ),
                configuration_fingerprint=str(value["configuration_fingerprint"]),
            )
        except ArtifactContractError:
            raise
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Backtest input payload is invalid."
            ) from error
        if value.get("data_fingerprint") != result.data_fingerprint:
            raise ArtifactContractError(
                "Backtest input fingerprint is inconsistent."
            )
        return result


@dataclass(frozen=True, slots=True)
class BacktestRun:
    """DataFrame-free result ready for atomic artifact publication."""

    inputs: BacktestInputBundle
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    sessions: int
    order_count: int
    fill_count: int
    trade_count: int
    payload_fingerprints: Mapping[str, str]
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        sessions = _positive_integer(self.sessions, "sessions")
        if sessions > (end - start).days + 1:
            raise ValueError("sessions cannot exceed the inclusive calendar span.")
        counts = {
            name: _positive_integer(getattr(self, name), name, allow_zero=True)
            for name in ("order_count", "fill_count", "trade_count")
        }
        payloads = dict(self.payload_fingerprints)
        if set(payloads) != set(BACKTEST_PAYLOAD_NAMES):
            raise ValueError(
                "payload_fingerprints must cover every canonical backtest payload."
            )
        normalized_payloads = {
            name: _sha256(payloads[name], f"payload_fingerprints[{name!r}]")
            for name in BACKTEST_PAYLOAD_NAMES
        }
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(self, "sessions", sessions)
        for name, value in counts.items():
            object.__setattr__(self, name, value)
        object.__setattr__(
            self,
            "payload_fingerprints",
            MappingProxyType(normalized_payloads),
        )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "inputs": self.inputs.data_fingerprint,
                    "start": start,
                    "end": end,
                    "sessions": sessions,
                    "counts": counts,
                    "payloads": tuple(normalized_payloads.items()),
                }
            ),
        )

    @property
    def key(self) -> BacktestKey:
        return self.inputs.key


@dataclass(frozen=True, slots=True)
class BacktestRunReference:
    """Lightweight reference returned after atomic backtest publication."""

    key: BacktestKey
    reference: ArtifactReference
    backtest_fingerprint: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        reference = self.reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.stage is not ArtifactStage.BACKTEST
        ):
            raise ValueError("reference must identify a backtest artifact.")
        if reference.name != self.key.artifact_name:
            raise ArtifactContractError(
                "Backtest artifact name differs from its backtest key."
            )
        _sha256(self.backtest_fingerprint, "backtest_fingerprint")


__all__ = [
    "BACKTEST_ARTIFACT_SCHEMA_VERSION",
    "BACKTEST_PAYLOAD_NAMES",
    "BacktestInputBundle",
    "BacktestKey",
    "BacktestRun",
    "BacktestRunReference",
]
