from __future__ import annotations

from dataclasses import dataclass, field

from typing import Optional

import numpy as np
import pandas as pd
from mypy.typeshed.stdlib.sys import prefix

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)
from core import cache

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

@dataclass(slots=True)
class PriceActionConfig:
    """
    Configuration for PriceActionFeatures.
    """

    enabled: bool = True

    copy: bool = True

    fillna: bool = False

    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    regression_windows = (5, 10)

    position_windows = (5, 10, 20, 50)

    expansion_windows = (5, 10, 20, 50)

    swing_windows = (3, 5, 7)

    statistical_windows = (10, 20, 50)

    ###########################################################################
    # Thresholds
    ###########################################################################

    dojiLike_bodyToRange_ratio = 0.1

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class PriceActionCache:
    """
    Frequently reused series in PriceActionFeatures.
    """

    open: pd.Series

    high: pd.Series

    low: pd.Series

    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################

class PriceActionFeatures(BaseFeatureGenerator):
    """
    Production-quality price action feature generator.

    This class computes multiple groups of price action
    features, including:

    - candle geometry
    - gap features
    - consecutive features
    - regression features
    - rolling position
    - swing features
    - expansion features
    - statistical features
    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
            self,
            config: PriceActionConfig | None = None,
    ) -> None:
        metadata = FeatureMetadata(

            name="PriceActionFeatures",

            category="price_action",

            version="1.0.0",

            description="Price action feature generator.",

            feature_prefix="PA",

            tags=[
                "price",
                "candlestick",
                "geometry",
            ],
        )
        
        self._config = config or PriceActionConfig()

        super().__init__(metadata)

    #######################################################################
    # Internal caches
    #######################################################################

    ####################################################################
    # public API
    ####################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        data = df.copy() if self._config.copy else df

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation iterations
        #######################################################################

        data = self._candle_geometry(data)

        data = self._gap_features(data)

        data = self._consecutive_features(data)

        data = self._trend_regression_features(data)

        data = self._rolling_position_features(data)

        data = self._expansion_features(data)

        data = self._swing_structure_features(data)

        data = self._swing_structure_features(data)

        data = self._statistical_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return data

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
            df: pd.DataFrame,
    ) -> PriceActionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return PriceActionCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    @staticmethod
    def _consecutive_count(condition: pd.Series) -> pd.Series:
        """
        Compute the length of the current consecutive run
        where `condition` is True.

        Example
        -------
        condition:
        F T T F T T T

        output:
        0 1 2 0 1 2 3
        """

        groups = (~condition).cumsum()
        return condition.groupby(groups).cumsum().astype(np.int16)

    @staticmethod
    def _linear_regression(y: np.ndarray):
        x = np.arange(len(y))

        slope, intercept = np.polyfit(x, y, 1)

        prediction = slope * x + intercept

        residual = y - prediction

        ss_res = np.sum(residual**2)

        ss_tot = np.sum((y - y.mean()) ** 2)

        r2 = 1.0 - ss_res / (ss_tot + EPS)

        rmse = np.sqrt(np.mean(residual**2))

        return (
            slope,
            intercept,
            r2,
            rmse,
            prediction,
            residual,
        )

    @staticmethod
    def _quadratic_regression(y: np.ndarray):
        x = np.arange(len(y))

        a, b, c = np.polyfit(x, y, 2)

        return a, b, c

    ####################################################################
    # Candle Geometry: 26
    ####################################################################

    def _candle_geometry(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        o = df[OPEN]

        h = df[HIGH]

        l = df[LOW]  # noqa: E741

        c = df[CLOSE]

        ################################################################
        # Basic Geometry
        ################################################################

        body = c - o

        abs_body = body.abs()

        candle_range = h - l

        upper_shadow = h - pd.Series(np.maximum(o, c))

        lower_shadow = pd.Series(np.minimum(o, c)) - l

        ################################################################
        # Basic
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_Body",
            values=body
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_AbsBody",
            values=abs_body
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_Range",
            values=candle_range
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_UpperShadow",
            values=upper_shadow
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerShadow",
            values=lower_shadow
        )

        ################################################################
        # Direction
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_Bullish",
            values=(body > 0).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_Bearish",
            values=(body < 0).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_DojiLike",
            values=(abs_body < candle_range * self._config.dojiLike_bodyToRange_ratio).astype(np.int8)
        )

        ################################################################
        # Ratios
        ################################################################

        rng = candle_range + EPS

        self.add_feature(
            df=df,
            name=f"{prefix}_BodyRatio",
            values=(abs_body / rng)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_UpperRatio",
            values=(upper_shadow / rng)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerRatio",
            values=(lower_shadow / rng)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ShadowRatio",
            values=(upper_shadow + lower_shadow) / rng
        )

        ################################################################
        # Body Position
        ################################################################

        midpoint = (h + l) / 2

        self.add_feature(
            df=df,
            name=f"{prefix}_MidPoint",
            values=midpoint
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_CloseAboveMid",
            values=(c > midpoint).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_OpenAboveMid",
            values=(o > midpoint).astype(np.int8)
        )

        ################################################################
        # Relative Position
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_CloseLocation",
            values=(c - l) / rng
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_OpenLocation",
            values=(o - l) / rng
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_BodyCenterLocation",
            values=((o + c) / 2 - l) / rng
        )

        ################################################################
        # Shadow Dominance
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_UpperDominant",
            values=(upper_shadow > lower_shadow).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerDominant",
            values=(lower_shadow > upper_shadow).astype(np.int8)
        )

        ################################################################
        # Marubozu
        ################################################################

        marubozu_score = (
            1.0
            - (
                upper_shadow +
                lower_shadow
            ) / rng
        ).clip(0, 1)

        self.add_feature(
            df=df,
            name=f"{prefix}_MarubozuScore",
            values=marubozu_score
        )

        ################################################################
        # Symmetry
        ################################################################

        shadow_symmetry = (
            1
            - np.abs(
                upper_shadow -
                lower_shadow
            )
            /
            (
                upper_shadow +
                lower_shadow +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ShadowSymmetry",
            values=pd.Series(shadow_symmetry)
        )

        ################################################################
        # Wick Balance
        ################################################################

        wick_balance = (
            upper_shadow -
            lower_shadow
        ) / rng

        self.add_feature(
            df=df,
            name=f"{prefix}_WickBalance",
            values=wick_balance
        )

        ################################################################
        # Candle Compression
        ################################################################

        rolling_range = (
            candle_range
            .rolling(20)
            .mean()
        )

        range_compression = (
            candle_range
            /
            (
                rolling_range +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_RangeCompression",
            values=range_compression
        )

        ################################################################
        # Body Compression
        ################################################################

        rolling_body = (
            abs_body
            .rolling(20)
            .mean()
        )

        body_compression = (
            abs_body
            /
            (
                rolling_body +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_BodyCompression",
            values=body_compression
        )

        ################################################################
        # Shadow Compression
        ################################################################

        shadow = (
            upper_shadow +
            lower_shadow
        )

        rolling_shadow = (
            shadow
            .rolling(20)
            .mean()
        )

        shadow_compression = (
            shadow
            /
            (
                rolling_shadow +
                EPS
            )
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ShadowCompression",
            values=shadow_compression
        )

        return df

    ####################################################################
    # Gap Features: 12
    ####################################################################

    def _gap_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        h = df[HIGH]
        c = df[CLOSE]
        o = df[OPEN]
        l = df[LOW]  # noqa: E741

        prev_close = c.shift(1)
        prev_high = h.shift(1)
        prev_low = l.shift(1)

        gap = o - prev_close

        gap_abs = gap.abs()

        ################################################################
        # Basic Gap
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_GapPercent",
            values= gap / (prev_close + EPS)
        )

        ################################################################
        # Full Gap
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_FullGapUp",
            values= (l > prev_high).astype(np.int8)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_FullGapDown",
            values= (h < prev_low).astype(np.int8)
        )

        ################################################################
        # Opening Position
        ################################################################

        prev_range = prev_high - prev_low

        self.add_feature(
            df=df,
            name=f"{prefix}_OpeningStrength",
            values= (o - prev_low) / (prev_range + EPS)
        )

        ################################################################
        # Continuation
        ################################################################

        candle_return = c - o

        close_gap_continuation = (
            ((gap > 0) & (candle_return > 0)) | ((gap < 0) & (candle_return < 0))
        ).astype(np.int8)
        self.add_feature(
            df=df,
            name=f"{prefix}_CloseGapContinuation",
            values=close_gap_continuation
        )

        gap_reversal = (
            ((gap > 0) & (candle_return < 0)) | ((gap < 0) & (candle_return > 0))
        ).astype(np.int8)
        self.add_feature(
            df=df,
            name=f"{prefix}_GapReversal",
            values=gap_reversal
        )

        ################################################################
        # ATR Normalization
        ################################################################

        tr = (h - l).rolling(14).mean()

        self.add_feature(
            df=df,
            name=f"{prefix}_GapSizeATR",
            values= gap_abs / (tr + EPS)
        )

        ################################################################
        # Gap vs Today's Range
        ################################################################

        today_range = h - l

        self.add_feature(
            df=df,
            name=f"{prefix}_GapVsTodayRange",
            values= gap_abs / (today_range + EPS)
        )

        ################################################################
        # Consecutive Gaps
        ################################################################

        gap_up = (gap > 0).astype(np.int8)

        gap_down = (gap < 0).astype(np.int8)

        self.add_feature(
            df=df,
            name=f"{prefix}_ConsecutiveGapUp",
            values= gap_up.groupby((gap_up == 0).cumsum()).cumsum()
        )

        self.add_feature(
            df=df,
            name=f"{prefix}ConsecutiveGapDown",
            values= gap_down.groupby((gap_down == 0).cumsum()).cumsum()
        )

        ################################################################
        # Rolling Gap Statistics
        ################################################################

        rolling_gap = gap_abs.rolling(20).mean()

        rolling_std = gap_abs.rolling(20).std()

        self.add_feature(
            df=df,
            name=f"{prefix}_GapCompression",
            values= gap_abs / (rolling_gap + EPS)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LargeGap",
            values= (gap_abs > (rolling_gap + rolling_std)).astype(np.int8)
        )

        return df

    ####################################################################
    # Consecutive Features: 22
    ####################################################################

    def _consecutive_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE]
        open_ = df[OPEN]
        high = df[HIGH]
        low = df[LOW]

        body = close - open_
        body_abs = body.abs()
        rng = high - low

        ################################################################
        # Price Direction
        ################################################################

        higher_close = close > close.shift(1)
        lower_close = close < close.shift(1)

        higher_open = open_ > open_.shift(1)
        lower_open = open_ < open_.shift(1)

        higher_high = high > high.shift(1)
        lower_high = high < high.shift(1)

        higher_low = low > low.shift(1)
        lower_low = low < low.shift(1)

        ################################################################
        # Basic Streaks: 8
        ################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherCloseStreak",
            values= self._consecutive_count(higher_close)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerCloseStreak",
            values= self._consecutive_count(lower_close)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherOpenStreak",
            values= self._consecutive_count(higher_open)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerOpenStreak",
            values= self._consecutive_count(lower_open)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherHighStreak",
            values= self._consecutive_count(higher_high)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerHighStreak",
            values= self._consecutive_count(lower_high)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_HigherLowStreak",
            values= self._consecutive_count(higher_low)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LowerLowStreak",
            values= self._consecutive_count(lower_low)
        )

        ################################################################
        # Bull / Bear Candles: 2
        ################################################################

        bullish = body > 0
        bearish = body < 0

        self.add_feature(
            df=df,
            name=f"{prefix}_BearishStreak",
            values= self._consecutive_count(bullish)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_Bearish",
            values= self._consecutive_count(bearish)
        )

        ################################################################
        # Larger Bodies: 2
        ################################################################

        larger_body = body_abs > body_abs.shift(1)
        smaller_body = body_abs < body_abs.shift(1)

        df["GrowingBodyStreak"] = self._consecutive_count(larger_body)
        self.add_feature(
            df=df,
            name=f"{prefix}_GrowingBodyStreak",
            values= self._consecutive_count(larger_body)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ShrinkingBodyStreak",
            values= self._consecutive_count(smaller_body)
        )

        ################################################################
        # Range Expansion: 2
        ################################################################

        expanding = rng > rng.shift(1)
        contracting = rng < rng.shift(1)

        self.add_feature(
            df=df,
            name=f"{prefix}_ExpandingRangeStreak",
            values= self._consecutive_count(expanding)
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_ContractingRangeStreak",
            values= self._consecutive_count(contracting)
        )

        ################################################################
        # Breakout Sequence: 2
        ################################################################

        breakout = high > high.shift(1).rolling(5).max()

        breakdown = low < low.shift(1).rolling(5).min()

        self.add_feature(
            df=df,
            name=f"{prefix}_BreakoutStreak",
            values= self._consecutive_count(breakout.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_BreakdownStreak",
            values= self._consecutive_count(breakdown.fillna(False))
        )

        ################################################################
        # Strong Trend: 2
        ################################################################

        trend_up = higher_high & higher_low & higher_close

        trend_down = lower_high & lower_low & lower_close

        self.add_feature(
            df=df,
            name=f"{prefix}_TrendUpStreak",
            values= self._consecutive_count(trend_up.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_TrendDownStreak",
            values= self._consecutive_count(trend_down.fillna(False))
        )

        ################################################################
        # Momentum Persistence: 2
        ################################################################

        positive_return = close.pct_change() > 0
        negative_return = close.pct_change() < 0

        self.add_feature(
            df=df,
            name=f"{prefix}_PositiveReturnStreak",
            values= self._consecutive_count(positive_return.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_NegativeReturnStreak",
            values= self._consecutive_count(negative_return.fillna(False))
        )

        ################################################################
        # Consecutive Marubozu: 1
        ################################################################

        marubozu = df["MarubozuScore"] > 0.85

        self.add_feature(
            df=df,
            name=f"{prefix}_MarubozuStreak",
            values= self._consecutive_count(marubozu.fillna(False))
        )

        ################################################################
        # Consecutive Large Bodies: 1
        ################################################################

        large_body = body_abs > body_abs.rolling(20).mean()

        self.add_feature(
            df=df,
            name=f"{prefix}_LargeBodyStreak",
            values= self._consecutive_count(large_body.fillna(False))
        )

        ################################################################
        # Consecutive Long Upper Wick: 2
        ################################################################

        long_upper = df["UpperRatio"] > 0.6

        long_lower = df["LowerRatio"] > 0.6

        self.add_feature(
            df=df,
            name=f"{prefix}_LongUpperShadowStreak",
            values= self._consecutive_count(long_upper.fillna(False))
        )

        self.add_feature(
            df=df,
            name=f"{prefix}_LongLowerShadowStreak",
            values= self._consecutive_count(long_lower.fillna(False))
        )

        return df

    ####################################################################
    # Trend Regression Features: 14 * regression_windows
    ####################################################################

    def _trend_regression_features(
            self,
            df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE]

        for window in self._config.regression_windows:
            slope = np.full(len(df), np.nan)
            intercept = np.full(len(df), np.nan)
            r2 = np.full(len(df), np.nan)
            rmse = np.full(len(df), np.nan)

            angle = np.full(len(df), np.nan)
            velocity = np.full(len(df), np.nan)
            acceleration = np.full(len(df), np.nan)

            quad = np.full(len(df), np.nan)

            residual_std = np.full(len(df), np.nan)
            max_residual = np.full(len(df), np.nan)

            efficiency = np.full(len(df), np.nan)

            distance = np.full(len(df), np.nan)

            upper = np.full(len(df), np.nan)
            lower = np.full(len(df), np.nan)

            previous_slope = np.nan

            for i in range(window - 1, len(df)):
                prices = close.iloc[i - window + 1 : i + 1].values

                (
                    s,
                    b,
                    r,
                    e,
                    pred,
                    res,
                ) = self._linear_regression(prices)

                slope[i] = s
                intercept[i] = b
                r2[i] = r
                rmse[i] = e
                angle[i] = np.degrees(np.arctan(s))
                velocity[i] = s / prices.mean()

                if not np.isnan(previous_slope):
                    acceleration[i] = s - previous_slope

                previous_slope = s

                residual_std[i] = res.std()

                max_residual[i] = np.abs(res).max()

                distance[i] = prices[-1] - pred[-1]

                upper[i] = pred[-1] + residual_std[i]

                lower[i] = pred[-1] - residual_std[i]

                a, _, _ = self._quadratic_regression(prices)

                quad[i] = a

                efficiency[i] = abs(prices[-1] - prices[0]) / (
                    np.abs(np.diff(prices)).sum() + EPS
                )

            lr_prefix = f"{prefix}_LR{window}_"

            self.add_feature(
                df=df,
                name= lr_prefix + "Slope",
                values=pd.Series(slope)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Intercept",
                values= pd.Series(intercept)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "R2",
                values= pd.Series(r2)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "RMSE",
                values= pd.Series(rmse)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Angle",
                values= pd.Series(angle)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Velocity",
                values= pd.Series(velocity)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Acceleration",
                values= pd.Series(acceleration)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Quadratic",
                values= pd.Series(quad)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "ResidualStd",
                values= pd.Series(residual_std)
            )
            self.add_feature(
                df=df,
                name= lr_prefix + "MaxResidual",
                values= pd.Series(max_residual)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Efficiency",
                values= pd.Series(efficiency)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "Distance",
                values= pd.Series(distance)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "UpperChannel",
                values= pd.Series(upper)
            )

            self.add_feature(
                df=df,
                name= lr_prefix + "LowerChannel",
                values=pd.Series(lower)
            )

        return df

    ####################################################################
    # Rolling Position Features: 14 * position_windows
    ####################################################################

    def _rolling_position_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:

        close = df[CLOSE]

        high = df[HIGH]

        low = df[LOW]

        for window in self._config.position_windows:
            rp_prefix = self._metadata.feature_prefix + "_" + f"RP{window}_"

            ############################################################
            # Rolling extrema
            ############################################################

            rolling_high = high.rolling(window).max().shift(1)

            rolling_low = low.rolling(window).min().shift(1)

            rolling_mean = close.rolling(window).mean().shift(1)

            rolling_std = close.rolling(window).std().shift(1)

            rolling_median = close.rolling(window).median().shift(1)

            rolling_range = rolling_high - rolling_low

            ############################################################
            # Position
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "Position",
                values= (close - rolling_low) / (rolling_range + EPS)
            )

            ############################################################
            # Mean
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "DistanceToMean",
                values= (close - rolling_mean) / (rolling_mean + EPS)
            )

            ############################################################
            # Z-score
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "ZScore",
                values= (close - rolling_mean) / (rolling_std + EPS)
            )

            ############################################################
            # Percentile Rank
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "Percentile",
                values= close.rolling(window).rank(pct=True)
            )

            ############################################################
            # High Rank
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "HighRank",
                values= rolling_high.rank(pct=True)
            )

            ############################################################
            # Low Rank
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "LowRank",
                values= rolling_low.rank(pct=True)
            )

            ############################################################
            # New High
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "NewHigh",
                values= (close > rolling_high).astype(np.int8)
            )

            ############################################################
            # New Low
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "NewLow",
                values= (close < rolling_low).astype(np.int8)
            )

            ############################################################
            # Highest Close
            ############################################################

            highest_close = close.rolling(window).max()

            lowest_close = close.rolling(window).min()

            self.add_feature(
                df=df,
                name= rp_prefix + "HighestClose",
                values= (close >= highest_close).astype(np.int8)
            )

            df[prefix + "LowestClose"] = (close <= lowest_close).astype(np.int8)
            self.add_feature(
                df=df,
                name= rp_prefix + "LowestClose",
                values= (close <= lowest_close).astype(np.int8)
            )

            ############################################################
            # Relative Range Width
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "RangeWidth",
                values= (rolling_range / (rolling_mean + EPS)).astype(np.int8)
            )

            ############################################################
            # Price Compression
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "Compression",
                values= rolling_std / (rolling_mean + EPS)
            )

            ############################################################
            # Breakout Strength
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "BreakoutStrength",
                values= df[rp_prefix + "Position"] * df[rp_prefix + "ZScore"]
            )

            ############################################################
            # Pullback Strength
            ############################################################

            self.add_feature(
                df=df,
                name= rp_prefix + "PullbackStrength",
                values= (1.0 - df[prefix + "Position"]) * (-df[prefix + "ZScore"])
            )

        return df

    ####################################################################
    # Expansion / Contraction Features
    ####################################################################

    def _expansion_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        high = df[HIGH]
        low = df[LOW]
        open_ = df[OPEN]
        close = df[CLOSE]

        body = (close - open_).abs()
        candle_range = high - low

        upper_shadow = high - np.maximum(open_, close)
        lower_shadow = np.minimum(open_, close) - low

        true_range = pd.Series(
            np.maximum.reduce(
                [
                    (high - low).to_numpy(),
                    (high - close.shift()).abs().to_numpy(),
                    (low - close.shift()).abs().to_numpy(),
                ]
            ),
            index=df.index,
            dtype=np.float32,
        )

        for window in self._config.expansion_windows:
            ex_prefix = prefix + '_' + f"EX{window}_"

            ############################################################
            # Rolling statistics
            ############################################################

            mean_range = candle_range.rolling(window).mean()
            std_range = candle_range.rolling(window).std()

            mean_body = body.rolling(window).mean()
            std_body = body.rolling(window).std()

            mean_shadow = (upper_shadow + lower_shadow).rolling(window).mean()

            atr = true_range.rolling(window).mean()

            ############################################################
            # Range Expansion
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "RangeExpansion",
                values= candle_range / (mean_range + EPS)
            )

            self.add_feature(
                df=df,
                name= ex_prefix + "RangeZScore",
                values= (candle_range - mean_range) / (std_range + EPS)
            )

            ############################################################
            # Body Expansion
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "BodyExpansion",
                values= body / (mean_body + EPS)
            )

            df[prefix + "BodyZScore"] = (body - mean_body) / (std_body + EPS)
            self.add_feature(
                df=df,
                name= ex_prefix + "RangeContracted",
                values= (body - mean_body) / (std_body + EPS)
            )

            ############################################################
            # Shadow Expansion
            ############################################################

            shadow = upper_shadow + lower_shadow

            self.add_feature(
                df=df,
                name= ex_prefix + "ShadowExpansion",
                values= pd.Series(shadow / (mean_shadow + EPS))
            )

            ############################################################
            # ATR Expansion
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "ATRExpansion",
                values= true_range / (atr + EPS)
            )

            ############################################################
            # Expansion Flags
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "RangeExpanded",
                values= ((candle_range > mean_range + std_range).astype(np.int8))
            )

            self.add_feature(
                df=df,
                name= ex_prefix + "BodyExpanded",
                values= (body > mean_body + std_body).astype(np.int8)
            )

            ############################################################
            # Contraction Flags
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "RangeContracted",
                values= (candle_range < mean_range + std_range).astype(np.int8)
            )

            self.add_feature(
                df=df,
                name= ex_prefix + "BodyContracted",
                values= (body < mean_body - std_body).astype(np.int8)
            )

            ############################################################
            # Volatility Ratio
            ############################################################

            self.add_feature(
                df=df,
                name= ex_prefix + "VolatilityRatio",
                values= std_range / (mean_range + EPS)
            )

            ############################################################
            # Energy Index
            ############################################################

            df[prefix + "Energy"] = (
                df[prefix + "RangeExpansion"] * df[prefix + "BodyExpansion"]
            ) / (df[prefix + "ShadowExpansion"] + EPS)

            ############################################################
            # Compression Score
            ############################################################

            df[prefix + "Compression"] = 1.0 / (df[prefix + "RangeExpansion"] + EPS)

            ############################################################
            # Squeeze
            ############################################################

            squeeze = candle_range < mean_range * 0.6

            df[prefix + "Squeeze"] = squeeze.astype(np.int8)

            ############################################################
            # Expansion after Squeeze
            ############################################################

            previous_squeeze = squeeze.shift(1).fillna(False)

            df[prefix + "ExpansionAfterSqueeze"] = (
                previous_squeeze & (candle_range > mean_range)
            ).astype(np.int8)

            ############################################################
            # Consecutive Expansion
            ############################################################

            expanded = candle_range > mean_range

            contracted = candle_range < mean_range

            df[prefix + "ExpansionRun"] = self._consecutive_count(
                expanded.fillna(False)
            )

            df[prefix + "ContractionRun"] = self._consecutive_count(
                contracted.fillna(False)
            )

            ############################################################
            # Expansion Velocity
            ############################################################

            df[prefix + "ExpansionVelocity"] = df[prefix + "RangeExpansion"].diff()

            ############################################################
            # Body / Range Synchronization
            ############################################################

            df[prefix + "BodyRangeSync"] = (
                df[prefix + "BodyExpansion"] * df[prefix + "RangeExpansion"]
            )

            ############################################################
            # Wick Dominance
            ############################################################

            df[prefix + "WickDominance"] = shadow / (body + EPS)

            ############################################################
            # Expansion Efficiency
            ############################################################

            df[prefix + "ExpansionEfficiency"] = (body / (candle_range + EPS)) * df[
                prefix + "RangeExpansion"
            ]

            ############################################################
            # ATR Compression
            ############################################################

            atr_mean = atr.rolling(window).mean()

            df[prefix + "ATRCompression"] = atr / (atr_mean + EPS)

            ############################################################
            # Normalized Range Width
            ############################################################

            rolling_close = close.rolling(window).mean()

            df[prefix + "NormalizedRange"] = candle_range / (rolling_close + EPS)

            ############################################################
            # Expansion Momentum
            ############################################################

            df[prefix + "ExpansionMomentum"] = (
                df[prefix + "RangeExpansion"] * df[prefix + "ExpansionVelocity"]
            )

        return df

    ####################################################################
    # Pivot Detection
    ####################################################################

    @staticmethod
    def _pivot(series: pd.Series, window: int, mode: str) -> pd.Series:
        """
        Detect pivot highs or lows.

        Parameters
        ----------
        series : price series
        window : bars on each side
        mode   : "high" or "low"
        """

        n = len(series)
        pivot = np.zeros(n, dtype=np.int8)

        values = series.to_numpy()

        for i in range(window, n - window):
            left = values[i - window : i]
            right = values[i + 1 : i + window + 1]

            if mode == "high":
                if values[i] > left.max() and values[i] >= right.max():
                    pivot[i] = 1

            else:
                if values[i] < left.min() and values[i] <= right.min():
                    pivot[i] = 1

        return pd.Series(pivot, index=series.index)

    ####################################################################
    # Swing Structure Features
    ####################################################################

    def _swing_structure_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        high = df[HIGH]
        low = df[LOW]
        close = df[CLOSE]

        ###############################################################
        # Classical Candle Structure
        ###############################################################

        prev_high = high.shift(1)
        prev_low = low.shift(1)

        df["InsideBar"] = ((high <= prev_high) & (low >= prev_low)).astype(np.int8)

        df["OutsideBar"] = ((high >= prev_high) & (low <= prev_low)).astype(np.int8)

        ###############################################################
        # NR4
        ###############################################################

        rng = high - low

        df["NR4"] = (rng == rng.rolling(4).min()).astype(np.int8)

        ###############################################################
        # NR7
        ###############################################################

        df["NR7"] = (rng == rng.rolling(7).min()).astype(np.int8)

        ###############################################################
        # Wide Range
        ###############################################################

        df["WR4"] = (rng == rng.rolling(4).max()).astype(np.int8)

        df["WR7"] = (rng == rng.rolling(7).max()).astype(np.int8)

        ###############################################################
        # Swing Windows
        ###############################################################

        for w in self.swing_windows:
            prefix = f"SW{w}_"

            ###########################################################
            # Pivot High / Low
            ###########################################################

            pivot_high = self._pivot(
                high,
                w,
                "high",
            )

            pivot_low = self._pivot(
                low,
                w,
                "low",
            )

            df[prefix + "PivotHigh"] = pivot_high

            df[prefix + "PivotLow"] = pivot_low

            ###########################################################
            # Previous Pivot Values
            ###########################################################

            last_high = high.where(pivot_high == 1).ffill()

            last_low = low.where(pivot_low == 1).ffill()

            prev_pivot_high = last_high.shift(1)
            prev_pivot_low = last_low.shift(1)

            ###########################################################
            # HH / LH
            ###########################################################

            df[prefix + "HigherHigh"] = (
                (pivot_high == 1) & (last_high > prev_pivot_high)
            ).astype(np.int8)

            df[prefix + "LowerHigh"] = (
                (pivot_high == 1) & (last_high < prev_pivot_high)
            ).astype(np.int8)

            ###########################################################
            # HL / LL
            ###########################################################

            df[prefix + "HigherLow"] = (
                (pivot_low == 1) & (last_low > prev_pivot_low)
            ).astype(np.int8)

            df[prefix + "LowerLow"] = (
                (pivot_low == 1) & (last_low < prev_pivot_low)
            ).astype(np.int8)

            ###########################################################
            # Swing Amplitude
            ###########################################################

            df[prefix + "SwingAmplitude"] = (last_high - last_low) / (close + EPS)

            ###########################################################
            # Swing Position
            ###########################################################

            df[prefix + "SwingPosition"] = (close - last_low) / (
                last_high - last_low + EPS
            )

            ###########################################################
            # Break of Structure
            ###########################################################

            df[prefix + "BreakStructureUp"] = (close > prev_pivot_high).astype(np.int8)

            df[prefix + "BreakStructureDown"] = (close < prev_pivot_low).astype(np.int8)

            ###########################################################
            # Change of Character
            ###########################################################

            df[prefix + "CHoCH"] = (
                (df[prefix + "BreakStructureUp"] & (last_low < prev_pivot_low))
                | (df[prefix + "BreakStructureDown"] & (last_high > prev_pivot_high))
            ).astype(np.int8)

            ###########################################################
            # Market Structure Shift
            ###########################################################

            df[prefix + "MSS"] = (
                df[prefix + "CHoCH"] & (close.diff().abs() > rng.rolling(10).mean())
            ).astype(np.int8)

            ###########################################################
            # Distance to Swing Levels
            ###########################################################

            df[prefix + "DistanceSwingHigh"] = (last_high - close) / (close + EPS)

            df[prefix + "DistanceSwingLow"] = (close - last_low) / (close + EPS)

            ###########################################################
            # Swing Compression
            ###########################################################

            rolling_amp = df[prefix + "SwingAmplitude"].rolling(20).mean()

            df[prefix + "SwingCompression"] = df[prefix + "SwingAmplitude"] / (
                rolling_amp + EPS
            )

            ###########################################################
            # Pivot Density
            ###########################################################

            df[prefix + "PivotDensity"] = (pivot_high + pivot_low).rolling(20).sum()

        return df

    ####################################################################
    # Statistical Features
    ####################################################################

    def _statistical_features(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        close = df[CLOSE]

        returns = close.pct_change()

        log_returns = np.log(close / close.shift(1))

        for window in self.statistical_windows:
            prefix = f"ST{window}_"

            ############################################################
            # Distribution Statistics
            ############################################################

            rolling = returns.rolling(window)

            df[prefix + "MeanReturn"] = rolling.mean()

            df[prefix + "MedianReturn"] = rolling.median()

            df[prefix + "StdReturn"] = rolling.std()

            df[prefix + "Variance"] = rolling.var()

            df[prefix + "Skewness"] = rolling.skew()

            df[prefix + "Kurtosis"] = rolling.kurt()

            ############################################################
            # Robust Statistics
            ############################################################

            q25 = rolling.quantile(0.25)
            q75 = rolling.quantile(0.75)

            df[prefix + "IQR"] = q75 - q25

            mad = rolling.apply(
                lambda x: np.median(np.abs(x - np.median(x))),
                raw=True,
            )

            df[prefix + "MAD"] = mad

            ############################################################
            # Coefficient of Variation
            ############################################################

            rolling_close = close.rolling(window)

            mean_price = rolling_close.mean()

            std_price = rolling_close.std()

            df[prefix + "CoeffVariation"] = std_price / (mean_price + EPS)

            ############################################################
            # Trend Efficiency (Kaufman ER)
            ############################################################

            change = (close - close.shift(window)).abs()

            volatility = close.diff().abs().rolling(window).sum()

            df[prefix + "EfficiencyRatio"] = change / (volatility + EPS)

            ############################################################
            # Noise Ratio
            ############################################################

            df[prefix + "NoiseRatio"] = 1.0 - df[prefix + "EfficiencyRatio"]

            ############################################################
            # Entropy
            ############################################################

            entropy = rolling.apply(
                lambda x: -np.sum(
                    p * np.log2(p)
                    for p in np.histogram(x, bins=10)[0] / len(x)
                    if p > 0
                ),
                raw=False,
            )

            df[prefix + "Entropy"] = entropy

            ############################################################
            # Positive Return Ratio
            ############################################################

            df[prefix + "PositiveRatio"] = rolling.apply(
                lambda x: np.mean(x > 0),
                raw=True,
            )

            ############################################################
            # Negative Return Ratio
            ############################################################

            df[prefix + "NegativeRatio"] = rolling.apply(
                lambda x: np.mean(x < 0),
                raw=True,
            )

            ############################################################
            # Trend Persistence
            ############################################################

            signs = np.sign(returns)

            persistence = signs == signs.shift(1)

            df[prefix + "Persistence"] = persistence.rolling(window).mean()

            ############################################################
            # Directional Balance
            ############################################################

            pos_sum = returns.clip(lower=0).rolling(window).sum()

            neg_sum = (-returns.clip(upper=0)).rolling(window).sum()

            df[prefix + "DirectionalBalance"] = pos_sum / (neg_sum + EPS)

            ############################################################
            # Hurst Proxy
            ############################################################

            rolling_std_returns = returns.rolling(window).std()

            rolling_std_price = close.rolling(window).std()

            df[prefix + "HurstProxy"] = rolling_std_price / (rolling_std_returns + EPS)

            ############################################################
            # Tail Risk
            ############################################################

            df[prefix + "VaR95"] = rolling.quantile(0.05)

            df[prefix + "CVaR95"] = rolling.apply(
                lambda x: (
                    x[x <= np.quantile(x, 0.05)].mean()
                    if np.any(x <= np.quantile(x, 0.05))
                    else np.nan
                ),
                raw=False,
            )

            ############################################################
            # Outlier Frequency
            ############################################################

            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            z = (returns - rolling_mean) / (rolling_std + EPS)

            df[prefix + "OutlierFrequency"] = (z.abs() > 2).rolling(window).mean()

            ############################################################
            # Regime Detection
            ############################################################

            df[prefix + "TrendingRegime"] = (
                df[prefix + "EfficiencyRatio"] > 0.6
            ).astype(np.int8)

            df[prefix + "RangingRegime"] = (
                df[prefix + "EfficiencyRatio"] < 0.3
            ).astype(np.int8)

            ############################################################
            # Log Return Statistics
            ############################################################

            log_roll = log_returns.rolling(window)

            df[prefix + "LogMean"] = log_roll.mean()

            df[prefix + "LogStd"] = log_roll.std()

            df[prefix + "LogSkew"] = log_roll.skew()

            ############################################################
            # Maximum Excursion
            ############################################################

            df[prefix + "MaxGain"] = rolling.max()

            df[prefix + "MaxLoss"] = rolling.min()

        return df

