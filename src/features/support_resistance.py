"""Causal, cross-stock comparable support and resistance features.

Every level used on row ``t`` is constructed from rows strictly before ``t``.
The generator therefore supports end-of-candle inference without allowing the
current candle to define the same level that it is evaluated against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from config.constants import CLOSE, HIGH, LOW, OPEN

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from .causality import decayed_event_strength
from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_non_negative_float,
    validate_positive_integer,
    validate_windows,
)

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class SupportResistanceConfig:
    """Configuration for :class:`SupportResistanceFeatures`.

    ``touch_tolerance`` is a fractional price tolerance (``0.005`` means
    0.5%). Breakout distances are expressed in lagged ATR units.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    sr_windows: tuple[int, ...] = (10, 20, 50)
    touch_tolerance: float = 0.005
    minimum_touches: int = 2
    breakout_atr_multiplier: float = 0.25
    breakout_volume_feature: str = "Volume_RelativeVolume_20"
    breakout_volume_multiplier: float = 1.20
    require_volume_confirmation: bool = True
    touch_decay: float = 0.90
    touch_lookback: int = 50

    def __post_init__(self) -> None:
        validate_common_config(self)
        object.__setattr__(
            self,
            "sr_windows",
            validate_windows("sr_windows", self.sr_windows),
        )
        for name in ("touch_tolerance", "breakout_atr_multiplier"):
            object.__setattr__(
                self,
                name,
                validate_non_negative_float(name, getattr(self, name)),
            )
        volume_multiplier = validate_non_negative_float(
            "breakout_volume_multiplier",
            self.breakout_volume_multiplier,
        )
        if volume_multiplier <= 0.0:
            raise ValueError("breakout_volume_multiplier must be greater than zero.")
        object.__setattr__(
            self,
            "breakout_volume_multiplier",
            volume_multiplier,
        )
        validate_positive_integer("minimum_touches", self.minimum_touches)
        validate_positive_integer("touch_lookback", self.touch_lookback)
        if self.minimum_touches > self.touch_lookback:
            raise ValueError("minimum_touches cannot exceed touch_lookback.")
        if not 0.0 <= self.touch_decay < 1.0:
            raise ValueError("touch_decay must be in the interval [0, 1).")
        if not isinstance(self.require_volume_confirmation, bool):
            raise TypeError("require_volume_confirmation must be boolean.")
        object.__setattr__(
            self,
            "breakout_volume_feature",
            validate_non_blank(
                "breakout_volume_feature",
                self.breakout_volume_feature,
            ),
        )


@dataclass(frozen=True, slots=True)
class SupportResistanceCache:
    """Per-transform state derived entirely from the supplied frame."""

    high: pd.Series
    low: pd.Series
    close: pd.Series

    true_range: pd.Series
    atr: dict[int, pd.Series]

    support: dict[int, pd.Series]
    resistance: dict[int, pd.Series]

class SupportResistanceFeatures(BaseFeatureGenerator):
    """
    Generate lagged level, breakout, range, and level-quality signals.
    """

    def __init__(
            self, 
            config: SupportResistanceConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, SupportResistanceConfig)
        
        metadata = FeatureMetadata(
            name="SupportResistanceFeatures",
            category="support_resistance",
            version="1.0.0",
            description="Causal support and resistance feature generator.",
            feature_prefix="SupportResistance",
            tags=("support", "resistance"),
            dependencies=(
                ("VolumeFeatures",) if self._config.require_volume_confirmation else ()
            ),
        )
        
        super().__init__(
            metadata, 
            configuration=self._config
        )

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """
        Generate all support/resistance features.
        """

        if not self.enabled:
            return df

        self._validate_input(df)

        cache = self._build_cache(df)

        ###################################################################
        # Feature Generation iterations
        ###################################################################

        self._distance_features(df, cache)
        self._breakout_features(df, cache)
        self._range_features(df, cache)
        self._touch_features(df, cache)
        self._sr_intelligence(df)

        if self._config.fillna:
            df[self.generated_features] = df[self.generated_features].fillna(0.0)

        df[self.generated_features] = df[self.generated_features].replace([np.inf, -np.inf], np.nan)

        return df

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate_input(df: pd.DataFrame) -> None:

        required = (OPEN, HIGH, LOW, CLOSE)

        missing = [column for column in required if column not in df]

        if missing:
            raise ValueError(f"SupportResistanceFeatures requires columns: {missing}.")

        non_numeric = [
            column for column in required if not is_numeric_dtype(df[column].dtype)
        ]
        if non_numeric:
            raise TypeError(
                "Support/resistance price columns must be numeric: " f"{non_numeric}."
            )

        if np.isinf(df.loc[:, required].to_numpy(dtype=np.float64)).any():
            raise ValueError(
                "Support/resistance price columns cannot contain infinity."
            )

    def _expected_feature_names(self) -> tuple[str, ...]:
        names: list[str] = []
        for window in self._config.sr_windows:
            names.extend(
                (
                    f"DistanceToSupport{window}",
                    f"DistanceToResistance{window}",
                    f"BreakAboveResistance{window}",
                    f"BreakBelowSupport{window}",
                    f"ResistanceBreakStrength{window}",
                    f"SupportBreakStrength{window}",
                    f"RangePosition{window}",
                    f"RangeWidth{window}",
                    f"NearRangeEdge{window}",
                    f"SupportStrength{window}",
                    f"ResistanceStrength{window}",
                )
            )
        names.extend(
            (
                "SRTrendBias",
                "SRCompression",
                "SRBreakoutPressure",
                "SRLevelQuality",
                "SRCompositeScore",
            )
        )
        return tuple(names)

    def _build_cache(self, df: pd.DataFrame) -> SupportResistanceCache:
        high = df[HIGH].astype(np.float64, copy=False)
        low = df[LOW].astype(np.float64, copy=False)
        close = df[CLOSE].astype(np.float64, copy=False)

        previous_close = close.shift(1)

        true_range = pd.concat(
            (
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ),
            axis=1,
        ).max(axis=1)

        atr: dict[int, pd.Series] = {}

        support: dict[int, pd.Series] = {}

        resistance: dict[int, pd.Series] = {}

        for window in self._config.sr_windows:
            # The shift is the core identity contract: today's observation may
            # test a level, but it cannot create that same level.
            atr[window] = self._compute_atr(high, low, close, window).shift(1)
            support[window] = low.shift(1).rolling(window, min_periods=window).min()
            resistance[window] = high.shift(1).rolling(window, min_periods=window).max()

        return SupportResistanceCache(
            high=high,
            low=low,
            close=close,
            true_range=true_range,
            atr=atr,
            support=support,
            resistance=resistance,
        )

    @staticmethod
    def normalize(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
        """Safely divide aligned series using stable feature precision."""
        return (numerator / (denominator + EPS)).astype(np.float32)

    @staticmethod
    def compress(series: pd.Series, scale: float = 5.0) -> pd.Series:
        """Compress a series to ``[-1, 1]`` while retaining its index."""
        if scale <= 0.0:
            raise ValueError("scale must be greater than zero.")
        return pd.Series(
            np.tanh(series.to_numpy(dtype=np.float64) / scale),
            index=series.index,
            dtype=np.float32,
        )

    @staticmethod
    def _compute_atr(
        high: pd.Series,
        low: pd.Series,
        close: pd.Series,
        window: int,
    ) -> pd.Series:
        """Compute a simple rolling true-range average without TA globals."""
        previous_close = close.shift(1)
        true_range = pd.concat(
            (
                high - low,
                (high - previous_close).abs(),
                (low - previous_close).abs(),
            ),
            axis=1,
        ).max(axis=1)
        return true_range.rolling(window, min_periods=window).mean()

    @staticmethod
    def _weighted_touch_strength(
        touches: pd.Series,
        decay: float,
        lookback: int | None = None,
    ) -> pd.Series:
        """Return bounded, causal validation strength for touch events."""
        return decayed_event_strength(touches, decay, lookback)

    def _volume_confirmation(self, df: pd.DataFrame) -> pd.Series:

        if not self._config.require_volume_confirmation:
            return pd.Series(True, index=df.index, dtype=bool)

        column = self._config.breakout_volume_feature

        if column not in df:
            raise RuntimeError(
                f"Required volume feature {column!r} is missing. Run "
                "VolumeFeatures before SupportResistanceFeatures."
            )

        if not is_numeric_dtype(df[column].dtype):
            raise TypeError(f"Required volume feature {column!r} must be numeric.")

        return df[column].ge(self._config.breakout_volume_multiplier).fillna(False)


    def _distance_features(
        self,
        df: pd.DataFrame,
        cache: SupportResistanceCache,
    ) -> None:

        for window in self._config.sr_windows:

            atr = cache.atr[window]

            support_distance = (cache.close - cache.support[window]) / (atr + EPS)

            resistance_distance = (cache.resistance[window] - cache.close) / (atr + EPS)

            self.add_feature(
                df=df,
                name="DistanceToSupport",
                values=pd.Series(self.compress(support_distance, 3.0), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="DistanceToResistance",
                values=pd.Series(
                    self.compress(resistance_distance, 3.0), index=df.index
                ),
                postfix=str(window),
            )


    def _breakout_features(
        self,
        df: pd.DataFrame,
        cache: SupportResistanceCache,
    ) -> None:

        volume_ok = self._volume_confirmation(df)

        for window in self._config.sr_windows:

            atr = cache.atr[window]

            threshold = self._config.breakout_atr_multiplier * atr

            bullish_excess = (cache.close - cache.resistance[window] - threshold) / (
                atr + EPS
            )
            bearish_excess = (cache.support[window] - cache.close - threshold) / (
                atr + EPS
            )

            price_break_up = bullish_excess.gt(0.0).fillna(False)

            price_break_down = bearish_excess.gt(0.0).fillna(False)

            breakout_up = (
                price_break_up & ~price_break_up.shift(1, fill_value=False) & volume_ok
            )

            breakout_down = (
                price_break_down
                & ~price_break_down.shift(1, fill_value=False)
                & volume_ok
            )

            self.add_feature(
                df=df,
                name="BreakAboveResistance",
                values=pd.Series(breakout_up.astype(np.int8), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="BreakBelowSupport",
                values=pd.Series(breakout_down.astype(np.int8), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="ResistanceBreakStrength",
                values=pd.Series(
                    self.compress(
                        bullish_excess.clip(lower=0.0).where(volume_ok, 0.0), 2.0
                    ),
                    index=df.index,
                ),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="SupportBreakStrength",
                values=pd.Series(
                    self.compress(
                        bearish_excess.clip(lower=0.0).where(volume_ok, 0.0), 2.0
                    ),
                    index=df.index,
                ),
                postfix=str(window),
            )

    def _range_features(
        self,
        df: pd.DataFrame,
        cache: SupportResistanceCache,
    ) -> None:

        for window in self._config.sr_windows:

            support = cache.support[window]

            resistance = cache.resistance[window]

            width = resistance - support

            valid_width = width.where(width.gt(EPS))

            position = (2.0 * (cache.close - support) / valid_width - 1.0).clip(
                -1.0, 1.0
            )

            self.add_feature(
                df=df,
                name="RangePosition",
                values=pd.Series(position.astype(np.float32), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="RangeWidth",
                values=pd.Series(
                    self.compress(width / (cache.atr[window] + EPS), 5.0),
                    index=df.index,
                ),
                postfix=str(window),
            )

            nearest_distance = pd.concat(
                (cache.close - support, resistance - cache.close), axis=1
            ).min(axis=1)

            edge = (1.0 - nearest_distance / (0.5 * valid_width)).clip(0.0, 1.0)

            edge = edge.where(valid_width.notna())

            self.add_feature(
                df=df,
                name="NearRangeEdge",
                values=pd.Series(edge.astype(np.float32), index=df.index),
                postfix=str(window),
            )

    def _touch_features(
        self,
        df: pd.DataFrame,
        cache: SupportResistanceCache,
    ) -> None:

        tolerance = self._config.touch_tolerance * cache.close.abs()

        for window in self._config.sr_windows:
            support = cache.support[window]
            resistance = cache.resistance[window]
            support_touch = cache.low.sub(support).abs().le(tolerance)
            resistance_touch = cache.high.sub(resistance).abs().le(tolerance)
            support_touch &= support.notna()
            resistance_touch &= resistance.notna()
            support_touch &= ~support_touch.shift(1, fill_value=False)
            resistance_touch &= ~resistance_touch.shift(1, fill_value=False)

            support_count = support_touch.rolling(
                self._config.touch_lookback, min_periods=1
            ).sum()
            resistance_count = resistance_touch.rolling(
                self._config.touch_lookback, min_periods=1
            ).sum()
            support_strength = self._weighted_touch_strength(
                support_touch,
                self._config.touch_decay,
                self._config.touch_lookback,
            ).where(support_count.ge(self._config.minimum_touches), 0.0)
            resistance_strength = self._weighted_touch_strength(
                resistance_touch,
                self._config.touch_decay,
                self._config.touch_lookback,
            ).where(resistance_count.ge(self._config.minimum_touches), 0.0)

            self.add_feature(
                df=df,
                name="SupportStrength",
                values=pd.Series(support_strength.astype(np.float32), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="ResistanceStrength",
                values=pd.Series(
                    resistance_strength.astype(np.float32), index=df.index
                ),
                postfix=str(window),
            )

    def _sr_intelligence(self, df: pd.DataFrame) -> None:

        windows = self._config.sr_windows

        position = pd.concat(
            [self.get_feature(df, "RangePosition", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        width = pd.concat(
            [self.get_feature(df, "RangeWidth", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        support_quality = pd.concat(
            [self.get_feature(df, "SupportStrength", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        resistance_quality = pd.concat(
            [self.get_feature(df, "ResistanceStrength", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        bullish_break = pd.concat(
            [self.get_feature(df, "ResistanceBreakStrength", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        bearish_break = pd.concat(
            [self.get_feature(df, "SupportBreakStrength", str(window)) for window in windows], axis=1
        ).mean(axis=1)

        trend_bias = position.clip(-1.0, 1.0)
        compression = (1.0 - width).clip(0.0, 1.0)
        breakout_pressure = (0.5 * position + bullish_break - bearish_break).pipe(
            np.tanh
        )
        level_quality = ((support_quality + resistance_quality) / 2.0).clip(0.0, 1.0)
        composite = np.tanh(
            0.30 * trend_bias
            + 0.25 * breakout_pressure
            + 0.25 * level_quality
            + 0.20 * compression
        )

        self.add_feature(
            df=df,
            name="SRTrendBias",
            values=pd.Series(trend_bias.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="SRCompression",
            values=pd.Series(compression.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="SRBreakoutPressure",
            values=pd.Series(breakout_pressure.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="SRLevelQuality",
            values=pd.Series(level_quality.astype(np.float32), index=df.index),
        )
        self.add_feature(
            df=df,
            name="SRCompositeScore",
            values=pd.Series(composite.astype(np.float32), index=df.index),
        )
