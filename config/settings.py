"""Validated application settings with environment overrides."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .constants import (
    BUY_K,
    FORECAST_HORIZONS,
    N_JOBS,
    QUANTILES,
    RANDOM_STATE,
    TEST_YEARS,
    TOP_K,
    TRAIN_YEARS,
    VALIDATION_YEARS,
)
from .feature_registry import FeatureSettings
from .paths import Paths


ENV_PREFIX = "IRAN_STOCK_AI_"


def _csv_numbers(value: str, converter: type[int] | type[float]) -> tuple:
    try:
        result = tuple(converter(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise ValueError(f"Invalid comma-separated numeric value: {value!r}") from exc
    if not result:
        raise ValueError("A comma-separated setting cannot be empty.")
    return result


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings shared across training and inference pipelines."""

    random_state: int = RANDOM_STATE
    forecast_horizons: tuple[int, ...] = FORECAST_HORIZONS
    top_k: int = TOP_K
    buy_k: int = BUY_K
    train_years: int = TRAIN_YEARS
    validation_years: int = VALIDATION_YEARS
    test_years: int = TEST_YEARS
    quantiles: tuple[float, ...] = QUANTILES
    n_jobs: int = N_JOBS
    features: FeatureSettings = field(default_factory=FeatureSettings)
    paths: Paths = field(default_factory=Paths.from_env)

    def __post_init__(self) -> None:
        if not self.forecast_horizons or any(horizon <= 0 for horizon in self.forecast_horizons):
            raise ValueError("forecast_horizons must contain positive integers.")
        if tuple(sorted(set(self.forecast_horizons))) != self.forecast_horizons:
            raise ValueError("forecast_horizons must be unique and increasing.")
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.buy_k <= 0 or self.buy_k > self.top_k:
            raise ValueError("buy_k must be positive and no greater than top_k.")
        if min(self.train_years, self.validation_years, self.test_years) <= 0:
            raise ValueError("All walk-forward durations must be positive.")
        if len(self.quantiles) < 2:
            raise ValueError("At least two quantiles are required.")
        if any(not 0.0 < quantile < 1.0 for quantile in self.quantiles):
            raise ValueError("quantiles must be strictly between zero and one.")
        if tuple(sorted(set(self.quantiles))) != self.quantiles:
            raise ValueError("quantiles must be unique and increasing.")
        if self.n_jobs == 0 or self.n_jobs < -1:
            raise ValueError("n_jobs must be -1 or a positive integer.")

    @property
    def forecast_horizon(self) -> int:
        """Primary horizon retained for single-horizon consumers."""
        return self.forecast_horizons[0]

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        paths: Paths | None = None,
    ) -> "Settings":
        """Build validated settings from ``IRAN_STOCK_AI_*`` variables."""
        if environ is None:
            from os import environ as os_environ

            environ = os_environ

        converters = {
            "random_state": int,
            "top_k": int,
            "buy_k": int,
            "train_years": int,
            "validation_years": int,
            "test_years": int,
            "n_jobs": int,
        }
        values: dict[str, object] = {}
        for name, converter in converters.items():
            raw = environ.get(f"{ENV_PREFIX}{name.upper()}")
            if raw is not None:
                try:
                    values[name] = converter(raw)
                except ValueError as exc:
                    raise ValueError(f"Invalid {name}: {raw!r}") from exc

        if raw := environ.get(f"{ENV_PREFIX}FORECAST_HORIZONS"):
            values["forecast_horizons"] = _csv_numbers(raw, int)
        if raw := environ.get(f"{ENV_PREFIX}QUANTILES"):
            values["quantiles"] = _csv_numbers(raw, float)
        if raw := environ.get(f"{ENV_PREFIX}FEATURE_GROUPS"):
            groups = frozenset(
                group.strip() for group in raw.split(",") if group.strip()
            )
            values["features"] = FeatureSettings(groups)

        values["paths"] = paths or Paths.from_env(environ)
        return cls(**values)


DEFAULT_SETTINGS = Settings.from_env()
