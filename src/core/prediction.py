"""Validated prediction contracts for forecasting and ranking outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pandas as pd

from .types import DateLike
from .exceptions import PredictionError


def _validate_quantiles(name: str, values: tuple[float, float, float]) -> None:
    if not all(np.isfinite(value) for value in values):
        raise PredictionError(f"{name} quantiles must be finite.")
    if values != tuple(sorted(values)):
        raise PredictionError(f"{name} quantiles must satisfy Q10 <= Q50 <= Q90.")


def _validate_probability(name: str, value: float) -> None:
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise PredictionError(f"{name} must be between zero and one.")


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """One stock prediction for one date and forecast horizon."""

    symbol: str
    date: DateLike
    forecast_horizon: int
    q10_return: float
    q50_return: float
    q90_return: float
    q10_drawdown: float
    q50_drawdown: float
    q90_drawdown: float
    q10_time_to_peak: float
    q50_time_to_peak: float
    q90_time_to_peak: float
    probability_return_ge_10: float
    probability_drawdown_breach_5: float
    return_probability_calibrated: bool
    drawdown_probability_calibrated: bool
    ranking_score: float
    rank: int | None = None
    model_versions: Mapping[str, str] = field(default_factory=dict)
    data_fingerprint: str = ""
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    def __post_init__(self) -> None:
        normalized_symbol = self.symbol.strip()
        if not normalized_symbol:
            raise PredictionError("symbol cannot be blank.")
        object.__setattr__(self, "symbol", normalized_symbol)

        try:
            prediction_date = pd.Timestamp(self.date)
        except (TypeError, ValueError) as error:
            raise PredictionError("date must be valid.") from error
        if pd.isna(prediction_date):
            raise PredictionError("date must be valid.")
        object.__setattr__(self, "date", prediction_date)

        if self.forecast_horizon <= 0:
            raise PredictionError("forecast_horizon must be positive.")
        _validate_quantiles(
            "return",
            (self.q10_return, self.q50_return, self.q90_return),
        )
        _validate_quantiles(
            "drawdown",
            (self.q10_drawdown, self.q50_drawdown, self.q90_drawdown),
        )
        _validate_quantiles(
            "time_to_peak",
            (
                self.q10_time_to_peak,
                self.q50_time_to_peak,
                self.q90_time_to_peak,
            ),
        )
        if self.q10_time_to_peak < 0:
            raise PredictionError("time-to-peak quantiles cannot be negative.")
        _validate_probability(
            "probability_return_ge_10",
            self.probability_return_ge_10,
        )
        _validate_probability(
            "probability_drawdown_breach_5",
            self.probability_drawdown_breach_5,
        )
        if not isinstance(self.return_probability_calibrated, bool):
            raise TypeError("return_probability_calibrated must be boolean.")
        if not isinstance(self.drawdown_probability_calibrated, bool):
            raise TypeError("drawdown_probability_calibrated must be boolean.")
        if not np.isfinite(self.ranking_score):
            raise PredictionError("ranking_score must be finite.")
        if self.rank is not None and self.rank <= 0:
            raise PredictionError("rank must be positive when provided.")
        versions = {
            str(name): str(version)
            for name, version in self.model_versions.items()
        }
        if any(not name.strip() or not version.strip() for name, version in versions.items()):
            raise PredictionError("model version names and values cannot be blank.")
        object.__setattr__(self, "model_versions", MappingProxyType(versions))

    @property
    def expected_return(self) -> float:
        return self.q50_return

    @property
    def upside_potential(self) -> float:
        return self.q90_return - self.q50_return

    @property
    def downside_risk(self) -> float:
        return self.q50_return - self.q10_return

    @property
    def uncertainty(self) -> float:
        return self.q90_return - self.q10_return

    @property
    def skewness_proxy(self) -> float:
        return self.upside_potential - self.downside_risk

    def risk_adjusted_forecast_score(self, epsilon: float = 1e-12) -> float:
        """Return Q50 divided by prediction interval width."""
        if epsilon <= 0:
            raise PredictionError("epsilon must be positive.")
        return self.q50_return / (self.uncertainty + epsilon)

    @property
    def probabilities_calibrated(self) -> bool:
        return (
            self.return_probability_calibrated
            and self.drawdown_probability_calibrated
        )

    def as_record(self) -> dict[str, object]:
        """Return a flat record suitable for a prediction table."""
        return {
            "symbol": self.symbol,
            "date": self.date,
            "forecast_horizon": self.forecast_horizon,
            "q10_return": self.q10_return,
            "q50_return": self.q50_return,
            "q90_return": self.q90_return,
            "q10_drawdown": self.q10_drawdown,
            "q50_drawdown": self.q50_drawdown,
            "q90_drawdown": self.q90_drawdown,
            "q10_time_to_peak": self.q10_time_to_peak,
            "q50_time_to_peak": self.q50_time_to_peak,
            "q90_time_to_peak": self.q90_time_to_peak,
            "probability_return_ge_10": self.probability_return_ge_10,
            "probability_drawdown_breach_5": self.probability_drawdown_breach_5,
            "return_probability_calibrated": self.return_probability_calibrated,
            "drawdown_probability_calibrated": self.drawdown_probability_calibrated,
            "expected_return": self.expected_return,
            "upside_potential": self.upside_potential,
            "downside_risk": self.downside_risk,
            "uncertainty": self.uncertainty,
            "skewness_proxy": self.skewness_proxy,
            "risk_adjusted_forecast_score": self.risk_adjusted_forecast_score(),
            "probabilities_calibrated": self.probabilities_calibrated,
            "ranking_score": self.ranking_score,
            "rank": self.rank,
            "model_versions": dict(self.model_versions),
            "data_fingerprint": self.data_fingerprint,
            "created_at_utc": self.created_at_utc,
        }
