"""Causal downside-risk and risk-adjusted return features.

This module deliberately keeps related risk measures in one generator. Raw
volatility estimators remain owned by :mod:`src.features.volatility`, while
``RiskFeatures`` converts trailing returns and wealth paths into tail-risk,
drawdown, and risk-adjusted performance measures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .configuration import (
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_non_negative_float,
    validate_positive_integer,
    validate_windows,
)
from .shared_cache import SharedFeatureCache, get_shared_feature_cache


EPS = 1e-12


@dataclass(frozen=True, slots=True)
class RiskConfig:
    """Configuration for downside-risk and risk-adjusted features."""

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"
    strict_range_validation: bool = False
    feature_prefix: str = "RISK"

    windows: tuple[int, ...] = (20,)
    confidence_level: float = 0.95
    annualize: bool = False
    periods_per_year: int = 245
    annual_risk_free_rate: float = 0.0

    def __post_init__(self) -> None:
        validate_common_config(self)
        if not isinstance(self.strict_range_validation, bool):
            raise TypeError("strict_range_validation must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype.name not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype.name)

        try:
            int_dtype = np.dtype(self.int_dtype)
        except (TypeError, ValueError) as cause:
            raise TypeError("int_dtype must identify a NumPy integer dtype.") from cause
        if int_dtype.kind != "i":
            raise ValueError("int_dtype must be a signed integer dtype.")
        object.__setattr__(self, "int_dtype", int_dtype.name)

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        windows = validate_windows("windows", self.windows)
        if any(window < 2 for window in windows):
            raise ValueError("windows must contain values greater than or equal to 2.")
        object.__setattr__(self, "windows", windows)
        object.__setattr__(
            self,
            "periods_per_year",
            validate_positive_integer("periods_per_year", self.periods_per_year),
        )
        object.__setattr__(
            self,
            "annual_risk_free_rate",
            validate_non_negative_float(
                "annual_risk_free_rate", self.annual_risk_free_rate
            ),
        )
        if not isinstance(self.annualize, bool):
            raise TypeError("annualize must be boolean.")
        if not isinstance(self.confidence_level, (int, float)) or isinstance(
            self.confidence_level, bool
        ):
            raise TypeError("confidence_level must be numeric.")
        confidence = float(self.confidence_level)
        if not np.isfinite(confidence) or not 0.5 < confidence < 1.0:
            raise ValueError("confidence_level must be finite and in (0.5, 1.0).")
        object.__setattr__(self, "confidence_level", confidence)


class RiskFeatures(BaseFeatureGenerator):
    """Generate causal tail-risk, drawdown, and risk-adjusted features."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self._config = resolve_feature_config(config, RiskConfig)
        super().__init__(
            metadata=FeatureMetadata(
                name="RiskFeatures",
                category="risk",
                description="Downside-risk and risk-adjusted feature generator.",
                feature_prefix=self._config.feature_prefix,
            ),
            configuration=self._config,
        )

    @property
    def config(self) -> RiskConfig:
        """Return the validated immutable configuration."""
        return self._config

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """Append configured trailing risk features to ``df``."""
        if not self._config.enabled:
            return df

        source_columns = tuple(df.columns)
        data = self.prepare_frame(df, context)
        cache = get_shared_feature_cache(data, context)

        self._downside_risk_features(data, cache)
        self._risk_adjusted_features(data, cache)

        return self.finalize_frame(data, source_columns)

    @property
    def _confidence_label(self) -> str:
        percentage = self._config.confidence_level * 100.0
        return f"{percentage:g}"

    @property
    def _periodic_risk_free_rate(self) -> float:
        return (1.0 + self._config.annual_risk_free_rate) ** (
            1.0 / self._config.periods_per_year
        ) - 1.0

    @staticmethod
    def _tail_loss(values: np.ndarray, quantile: float) -> float:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return np.nan
        threshold = float(np.quantile(finite, quantile))
        tail = finite[finite <= threshold]
        return max(-float(tail.mean()), 0.0) if tail.size else np.nan

    @staticmethod
    def _maximum_drawdown(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if finite.size != values.size:
            return np.nan
        wealth = np.concatenate(
            (np.array([1.0], dtype=np.float64), np.cumprod(1.0 + finite))
        )
        peaks = np.maximum.accumulate(wealth)
        return float(np.max(1.0 - wealth / np.maximum(peaks, EPS)))

    @staticmethod
    def _ulcer_index(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if finite.size != values.size:
            return np.nan
        wealth = np.concatenate(
            (np.array([1.0], dtype=np.float64), np.cumprod(1.0 + finite))
        )
        peaks = np.maximum.accumulate(wealth)
        drawdowns = 1.0 - wealth / np.maximum(peaks, EPS)
        return float(np.sqrt(np.mean(np.square(drawdowns))))

    def _downside_risk_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> None:
        returns = cache.final_returns.astype(np.float64)
        tail_quantile = 1.0 - self._config.confidence_level
        confidence = self._confidence_label

        for window in self._config.windows:
            rolling = returns.rolling(window=window, min_periods=window)
            var = (-rolling.quantile(tail_quantile)).clip(lower=0.0)
            cvar = rolling.apply(
                lambda values: self._tail_loss(values, tail_quantile),
                raw=True,
            )
            max_drawdown = rolling.apply(self._maximum_drawdown, raw=True)
            ulcer = rolling.apply(self._ulcer_index, raw=True)

            self._add_feature(
                df,
                f"VaR{confidence}_{window}",
                var,
                valid_range=(0.0, None),
            )
            self._add_feature(
                df,
                f"CVaR{confidence}_{window}",
                cvar,
                valid_range=(0.0, None),
            )
            self._add_feature(
                df,
                "MaxDrawdown",
                max_drawdown,
                postfix=str(window),
                valid_range=(0.0, 1.0),
            )
            self._add_feature(
                df,
                "UlcerIndex",
                ulcer,
                postfix=str(window),
                valid_range=(0.0, 1.0),
            )

    def _risk_adjusted_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> None:
        returns = cache.final_returns.astype(np.float64)
        prices = cache.final.astype(np.float64)
        risk_free = self._periodic_risk_free_rate
        scale = np.sqrt(self._config.periods_per_year) if self._config.annualize else 1.0

        for window in self._config.windows:
            excess = returns - risk_free
            mean_excess = excess.rolling(window, min_periods=window).mean()
            volatility = excess.rolling(window, min_periods=window).std(ddof=1)
            downside = excess.clip(upper=0.0)
            downside_deviation = np.sqrt(
                downside.pow(2).rolling(window, min_periods=window).mean()
            )
            sharpe = mean_excess / volatility.replace(0.0, np.nan) * scale
            sortino = mean_excess / downside_deviation.replace(0.0, np.nan) * scale

            total_return = prices / prices.shift(window) - 1.0
            if self._config.annualize:
                total_return = np.expm1(
                    np.log1p(total_return) * self._config.periods_per_year / window
                )

            max_drawdown = self._get_feature(df, "MaxDrawdown", str(window)).astype(
                np.float64
            )
            calmar = total_return / max_drawdown.replace(0.0, np.nan)
            volatility_horizon = np.sqrt(
                self._config.periods_per_year
                if self._config.annualize
                else window
            )
            return_to_volatility = total_return / (
                volatility * volatility_horizon
            ).replace(0.0, np.nan)

            path = prices.diff().abs().rolling(window, min_periods=window).sum()
            net_movement = (prices - prices.shift(window)).abs()
            efficiency = (net_movement / path.replace(0.0, np.nan)).clip(
                0.0,
                1.0,
            )
            valid_flat_window = path.eq(0.0) & net_movement.eq(0.0) & path.notna()
            efficiency = efficiency.mask(valid_flat_window, 0.0)

            self._add_feature(
                df,
                "EfficiencyRatio",
                efficiency,
                postfix=str(window),
                normalized=True,
                valid_range=(0.0, 1.0),
            )
            self._add_feature(df, "Sharpe", sharpe, postfix=str(window))
            self._add_feature(df, "Sortino", sortino, postfix=str(window))
            self._add_feature(df, "Calmar", calmar, postfix=str(window))
            self._add_feature(
                df,
                "ReturnToVolatility",
                return_to_volatility,
                postfix=str(window),
            )


__all__ = ["RiskConfig", "RiskFeatures"]
