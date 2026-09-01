"""Portable standalone request contract for production portfolio backtests."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError

from .calendar import TradingSessionCalendar
from .contracts import BacktestInputBundle


BACKTEST_REQUEST_SCHEMA_VERSION = "1"


@dataclass(frozen=True, slots=True)
class BacktestExecutionRequest:
    """All explicit lineage and calendar data needed by the backtest CLI."""

    inputs: BacktestInputBundle
    calendar: TradingSessionCalendar
    schema_version: str = BACKTEST_REQUEST_SCHEMA_VERSION
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if not isinstance(self.calendar, TradingSessionCalendar):
            raise TypeError("calendar must be TradingSessionCalendar.")
        if self.schema_version != BACKTEST_REQUEST_SCHEMA_VERSION:
            raise ValueError(
                "schema_version must match the supported backtest-request schema."
            )
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "schema_version": self.schema_version,
                    "inputs": self.inputs.data_fingerprint,
                    "calendar": self.calendar.data_fingerprint,
                }
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return deterministic JSON-compatible request data."""
        return {
            "schema_version": self.schema_version,
            "inputs": self.inputs.to_dict(),
            "calendar": {
                "name": self.calendar.name,
                "sessions": [value.isoformat() for value in self.calendar.sessions],
                "data_fingerprint": self.calendar.data_fingerprint,
            },
            "data_fingerprint": self.data_fingerprint,
        }

    def to_json(self) -> str:
        """Serialize the request deterministically without losing lineage."""
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> BacktestExecutionRequest:
        """Decode and fully validate one request mapping."""
        try:
            raw_calendar = cast(Mapping[str, object], value["calendar"])
            calendar = TradingSessionCalendar(
                name=str(raw_calendar["name"]),
                sessions=tuple(cast(list[str], raw_calendar["sessions"])),
            )
            if raw_calendar.get("data_fingerprint") != calendar.data_fingerprint:
                raise ArtifactContractError(
                    "Backtest-request calendar fingerprint is inconsistent."
                )
            result = cls(
                inputs=BacktestInputBundle.from_dict(
                    cast(Mapping[str, object], value["inputs"])
                ),
                calendar=calendar,
                schema_version=str(value["schema_version"]),
            )
        except ArtifactContractError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Backtest-request JSON is invalid."
            ) from error
        if value.get("data_fingerprint") != result.data_fingerprint:
            raise ArtifactContractError(
                "Backtest-request fingerprint is inconsistent."
            )
        return result

    @classmethod
    def from_json(cls, payload: str) -> BacktestExecutionRequest:
        """Decode a JSON object and reject invalid roots."""
        if not isinstance(payload, str):
            raise TypeError("payload must be a string.")
        try:
            value = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ArtifactContractError(
                "Backtest-request file is not valid JSON."
            ) from error
        if not isinstance(value, dict):
            raise ArtifactContractError(
                "Backtest-request JSON root must be an object."
            )
        return cls.from_dict(value)

    @classmethod
    def read(cls, path: str | Path) -> BacktestExecutionRequest:
        """Read and validate one UTF-8 request file."""
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Backtest request does not exist: {source}")
        return cls.from_json(source.read_text(encoding="utf-8"))


__all__ = [
    "BACKTEST_REQUEST_SCHEMA_VERSION",
    "BacktestExecutionRequest",
]
