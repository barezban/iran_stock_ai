"""
momentum.py

Production-quality momentum feature engine.

Iteration 1
-----------

Implements:

    • MomentumFeatures infrastructure
    • validation
    • reusable MomentumCache
    • rolling utilities
    • normalization helpers
    • statistical helpers

Future iterations add:

    • RSI
    • ROC
    • Stochastic
    • Williams %R
    • CCI
    • PPO
    • TSI
    • KST
    • Divergence
    • Composite momentum intelligence
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
    VOLUME,
)

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
)

EPS = 1e-10

##############################################################################
# Indicator Parameters
##############################################################################

RSI_PERIODS = (5, 7)

ROC_PERIODS = (3, 5)

MOM_PERIODS = (5, 10)

STOCH_PERIOD = 14
STOCH_SIGNAL = 3

##############################################################################
# Dynamics Configuration
##############################################################################

DYNAMICS_WINDOWS = (10, 20)

EMA_WINDOWS = (5, 10)

SLOPE_WINDOW = 5

##############################################################################
# Divergence Configuration
##############################################################################

DIVERGENCE_WINDOW = 5

##############################################################################
# Cache
##############################################################################

@dataclass(slots=True)
class MomentumCache:
    """
    Frequently reused price series.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series
    volume: pd.Series

    typical_price: pd.Series
    median_price: pd.Series
    weighted_close: pd.Series

    returns: pd.Series
    log_returns: pd.Series

    true_range: pd.Series


##############################################################################
# Feature Generator
##############################################################################

class MomentumFeatures(BaseFeatureGenerator):

    ##########################################################################

    def __init__(self):

        super().__init__()

        self.metadata.category = "Momentum"

        self.metadata.description = (
            "Momentum feature generator"
        )

        self._indicator_columns: list[str] = []

    ##########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        data = df.copy()

        self._validate_input(data)

        cache = self._build_cache(data)

        #
        # Future iterations
        #

        data = self._classical_indicators(data)
        data = self._indicator_dynamics(data)
        data = self._oscillator_intelligence(data)
        data = self._momentum_divergence(data)
        data = self._momentum_regime(data)
        data = self._momentum_intelligence(data)

        return data

    ##########################################################################
    # Validation
    ##########################################################################

    @staticmethod
    def _validate_input(df: pd.DataFrame):

        required = [
            OPEN,
            HIGH,
            LOW,
            CLOSE,
            VOLUME,
        ]

        missing = [
            c
            for c in required
            if c not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing required columns: {missing}"
            )

    ##########################################################################
    # Cache
    ##########################################################################

    @staticmethod
    def _build_cache(df: pd.DataFrame) -> MomentumCache:

        o = df[OPEN]
        h = df[HIGH]
        l = df[LOW]
        c = df[CLOSE]
        v = df[VOLUME]

        typical = (h + l + c) / 3.0

        median = (h + l) / 2.0

        weighted_close = (
            h + l + 2.0 * c
        ) / 4.0

        returns = c.pct_change()

        log_returns = np.log(
            c / c.shift(1)
        )

        prev_close = c.shift(1)

        true_range = pd.concat(
            [
                h - l,
                (h - prev_close).abs(),
                (l - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)

        return MomentumCache(
            open=o,
            high=h,
            low=l,
            close=c,
            volume=v,
            typical_price=typical,
            median_price=median,
            weighted_close=weighted_close,
            returns=returns,
            log_returns=log_returns,
            true_range=true_range,
        )

    ##########################################################################
    # Window validation
    ##########################################################################

    @staticmethod
    def _check_window(window: int):

        if window < 2:
            raise ValueError(
                "window must be >= 2"
            )

    ##########################################################################
    # Rolling Utilities
    ##########################################################################

    @staticmethod
    def sma(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).mean()

    ##########################################################################

    @staticmethod
    def ema(
        series: pd.Series,
        span: int,
    ) -> pd.Series:

        return series.ewm(
            span=span,
            adjust=False,
        ).mean()

    ##########################################################################

    @staticmethod
    def rolling_std(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).std()

    ##########################################################################

    @staticmethod
    def rolling_var(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).var()

    ##########################################################################

    @staticmethod
    def rolling_min(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).min()

    ##########################################################################

    @staticmethod
    def rolling_max(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).max()

    ##########################################################################

    @staticmethod
    def rolling_sum(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).sum()

    ##########################################################################

    @staticmethod
    def rolling_median(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return series.rolling(window).median()

    ##########################################################################

    @staticmethod
    def rolling_percentile(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        return (
            series
            .rolling(window)
            .rank(pct=True)
        )

    ##########################################################################

    @staticmethod
    def rolling_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        mean = series.rolling(window).mean()

        std = series.rolling(window).std()

        return (
            series - mean
        ) / (std + EPS)

    ##########################################################################

    @staticmethod
    def slope(
        series: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Linear regression slope.

        Fully vectorized.
        """

        x = np.arange(window)

        x_mean = x.mean()

        denominator = ((x - x_mean) ** 2).sum()

        def _calc(y):

            y_mean = y.mean()

            return (
                ((x - x_mean) * (y - y_mean)).sum()
                / denominator
            )

        return (
            series
            .rolling(window)
            .apply(_calc, raw=True)
        )

    ##########################################################################

    @staticmethod
    def acceleration(
        series: pd.Series,
    ) -> pd.Series:

        return series.diff()

    ##########################################################################

    @staticmethod
    def normalize(
        series: pd.Series,
    ) -> pd.Series:

        minimum = series.min()

        maximum = series.max()

        return (
            (series - minimum)
            /
            (maximum - minimum + EPS)
        )

    ##########################################################################

    @staticmethod
    def minmax(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        low = series.rolling(window).min()

        high = series.rolling(window).max()

        return (
            series - low
        ) / (
            high - low + EPS
        )

    ##########################################################################

    @staticmethod
    def robust_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        median = series.rolling(window).median()

        mad = (
            (
                series - median
            )
            .abs()
            .rolling(window)
            .median()
        )

        return (
            series - median
        ) / (
            1.4826 * mad + EPS
        )

    ##########################################################################

    @staticmethod
    def binary(
        score: pd.Series,
        threshold: float = 0.7,
    ) -> pd.Series:

        return (
            score >= threshold
        ).astype(np.int8)

    ##########################################################################

    @staticmethod
    def weighted_mean(
        *scores: pd.Series,
    ) -> pd.Series:

        return np.nanmean(
            np.column_stack(scores),
            axis=1,
        )

    ##########################################################################

    @staticmethod
    def weighted_product(
        *scores: pd.Series,
    ) -> pd.Series:

        return np.prod(
            np.column_stack(scores),
            axis=1,
        )

    ##########################################################################

    @staticmethod
    def clip01(
        series: pd.Series,
    ) -> pd.Series:

        return series.clip(
            0.0,
            1.0,
        )

    ##############################################################################
    # Classical Indicators
    ##############################################################################

    def _classical_indicators(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute classical momentum indicators using pandas-ta.

        Features
        --------
        RSI_5
        RSI_7

        ROC_3
        ROC_5

        MOM_5
        MOM_10

        STOCH_K_14
        STOCH_D_14
        """

        ###############################################################
        # RSI
        ###############################################################

        for period in RSI_PERIODS:
            df[f"RSI_{period}"] = ta.rsi(
                close=df[CLOSE],
                length=period,
            ).astype(np.float32)

        ###############################################################
        # ROC
        ###############################################################

        for period in ROC_PERIODS:
            df[f"ROC_{period}"] = ta.roc(
                close=df[CLOSE],
                length=period,
            ).astype(np.float32)

        ###############################################################
        # MOM
        ###############################################################

        for period in MOM_PERIODS:
            df[f"MOM_{period}"] = ta.mom(
                close=df[CLOSE],
                length=period,
            ).astype(np.float32)

        ###############################################################
        # STOCHASTIC
        ###############################################################

        stoch = ta.stoch(
            high=df[HIGH],
            low=df[LOW],
            close=df[CLOSE],
            k=STOCH_PERIOD,
            d=STOCH_SIGNAL,
            smooth_k=3,
        )

        df["STOCH_K_14"] = stoch.iloc[:, 0].astype(np.float32)

        df["STOCH_D_14"] = stoch.iloc[:, 1].astype(np.float32)

        ###############################################################
        # Registry
        ###############################################################

        self._indicator_columns = [
            "RSI_5",
            "RSI_7",
            "ROC_3",
            "ROC_5",
            "MOM_5",
            "MOM_10",
            "STOCH_K_14",
            "STOCH_D_14",
        ]

        return df

    ##############################################################################
    # Indicator Dynamics
    ##############################################################################

    def _indicator_dynamics(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Automatically generate dynamics features for all
        momentum indicators produced in Iteration 2.
        """

        for column in self._indicator_columns:
            self._add_indicator_dynamics(
                df=df,
                column=column,
                prefix=column,
            )

        return df

    ##############################################################################
    # Generic Dynamics Generator
    ##############################################################################

    def _add_indicator_dynamics(
        self,
        df: pd.DataFrame,
        column: str,
        prefix: str,
    ) -> None:
        x = df[column]

        ##################################################################
        # First derivative
        ##################################################################

        df[f"{prefix}_Slope"] = (x.diff()).astype(np.float32)

        ##################################################################
        # Second derivative
        ##################################################################

        df[f"{prefix}_Acceleration"] = (x.diff().diff()).astype(np.float32)

        ##################################################################
        # EMA
        ##################################################################

        for span in EMA_WINDOWS:
            ema = x.ewm(
                span=span,
                adjust=False,
            ).mean()

            df[f"{prefix}_EMA{span}"] = ema.astype(np.float32)

            df[f"{prefix}_DistanceEMA{span}"] = (x - ema).astype(np.float32)

        ##################################################################
        # Linear regression slope
        ##################################################################

        df[f"{prefix}_TrendSlope"] = (
            self.slope(
                x,
                SLOPE_WINDOW,
            )
        ).astype(np.float32)

        ##################################################################
        # Rolling statistics
        ##################################################################

        for window in DYNAMICS_WINDOWS:
            roll = x.rolling(window)

            mean = roll.mean()
            std = roll.std()
            minimum = roll.min()
            maximum = roll.max()

            rng = maximum - minimum

            ##############################################################

            df[f"{prefix}_Mean{window}"] = mean.astype(np.float32)

            df[f"{prefix}_Std{window}"] = std.astype(np.float32)

            df[f"{prefix}_Min{window}"] = minimum.astype(np.float32)

            df[f"{prefix}_Max{window}"] = maximum.astype(np.float32)

            df[f"{prefix}_Range{window}"] = rng.astype(np.float32)

            ##############################################################
            # Z-score
            ##############################################################

            df[f"{prefix}_ZScore{window}"] = ((x - mean) / (std + EPS)).astype(
                np.float32
            )

            ##############################################################
            # Min-Max Position
            ##############################################################

            df[f"{prefix}_Position{window}"] = ((x - minimum) / (rng + EPS)).astype(
                np.float32
            )

            ##############################################################
            # Percentile
            ##############################################################

            df[f"{prefix}_Percentile{window}"] = (roll.rank(pct=True)).astype(
                np.float32
            )

            ##############################################################
            # Distance to Mean
            ##############################################################

            df[f"{prefix}_DistanceMean{window}"] = (x - mean).astype(np.float32)

            ##############################################################
            # Rolling Volatility
            ##############################################################

            df[f"{prefix}_Volatility{window}"] = (std / (mean.abs() + EPS)).astype(
                np.float32
            )

    ##############################################################################
    # Oscillator Intelligence
    ##############################################################################

    def _oscillator_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        ##############################################################
        # RSI 5
        ##############################################################

        rsi5 = df["RSI_5"]

        df["RSI5_Overbought"] = (rsi5 >= 70).astype(np.int8)
        df["RSI5_Oversold"] = (rsi5 <= 30).astype(np.int8)
        df["RSI5_BullZone"] = (rsi5 > 50).astype(np.int8)

        df["RSI5_NearExtreme"] = ((rsi5 >= 80) | (rsi5 <= 20)).astype(np.int8)

        ##############################################################
        # RSI 7
        ##############################################################

        rsi7 = df["RSI_7"]

        df["RSI7_Overbought"] = (rsi7 >= 70).astype(np.int8)
        df["RSI7_Oversold"] = (rsi7 <= 30).astype(np.int8)
        df["RSI7_BullZone"] = (rsi7 > 50).astype(np.int8)

        df["RSI7_NearExtreme"] = ((rsi7 >= 80) | (rsi7 <= 20)).astype(np.int8)

        ##############################################################
        # Stochastic
        ##############################################################

        k = df["STOCH_K_14"]
        d = df["STOCH_D_14"]

        df["STOCH_Overbought"] = (k >= 80).astype(np.int8)
        df["STOCH_Oversold"] = (k <= 20).astype(np.int8)

        bull_cross = (k > d) & (k.shift(1) <= d.shift(1))
        bear_cross = (k < d) & (k.shift(1) >= d.shift(1))

        df["STOCH_BullCross"] = bull_cross.astype(np.int8)
        df["STOCH_BearCross"] = bear_cross.astype(np.int8)

        df["STOCH_KAboveD"] = (k > d).astype(np.int8)

        df["STOCH_Spread"] = (k - d).astype(np.float32)

        ##############################################################
        # ROC
        ##############################################################

        roc3 = df["ROC_3"]
        roc5 = df["ROC_5"]

        df["ROC3_Positive"] = (roc3 > 0).astype(np.int8)
        df["ROC5_Positive"] = (roc5 > 0).astype(np.int8)

        df["ROC3_Acceleration"] = (roc3 > roc5).astype(np.int8)

        roc5_median = roc5.rolling(20, min_periods=20).median()

        df["ROC5_Strong"] = (roc5 > roc5_median).astype(np.int8)

        ##############################################################
        # Momentum
        ##############################################################

        mom5 = df["MOM_5"]
        mom10 = df["MOM_10"]

        df["MOM_Bullish"] = ((mom5 > 0) & (mom10 > 0)).astype(np.int8)

        df["MOM_Acceleration"] = (mom5 > mom10).astype(np.int8)

        return df

    ##############################################################################
    # Momentum Divergence
    ##############################################################################
    
    def _momentum_divergence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Quantitative momentum divergence features.

        A positive divergence value indicates that the oscillator is
        strengthening faster than price, while a negative value indicates
        weakening momentum relative to price.
        """

        # ------------------------------------------------------------------
        # Price trend (reference)
        # ------------------------------------------------------------------

        price_slope = self.slope(
            df[CLOSE],
            DIVERGENCE_WINDOW,
        )

        price_scale = price_slope.abs().rolling(20, min_periods=5).mean() + EPS

        price_norm = price_slope / price_scale

        # ------------------------------------------------------------------
        # Helper function
        # ------------------------------------------------------------------

        def divergence(series: pd.Series) -> pd.Series:
            osc_slope = self.slope(
                series,
                DIVERGENCE_WINDOW,
            )

            osc_scale = osc_slope.abs().rolling(20, min_periods=5).mean() + EPS

            osc_norm = osc_slope / osc_scale

            return (osc_norm - price_norm).astype(np.float32)

        # ------------------------------------------------------------------
        # Divergence Features
        # ------------------------------------------------------------------

        df["RSI5_PriceDivergence"] = divergence(df["RSI_5"])

        df["RSI7_PriceDivergence"] = divergence(df["RSI_7"])

        df["STOCH_PriceDivergence"] = divergence(df["STOCH_K_14"])

        df["ROC_PriceDivergence"] = divergence(df["ROC_3"])

        # ------------------------------------------------------------------
        # Momentum Consensus
        # ------------------------------------------------------------------

        consensus = np.column_stack(
            [
                np.sign(df["RSI_5"].diff()),
                np.sign(df["ROC_3"]),
                np.sign(df["MOM_5"]),
                np.sign(df["STOCH_K_14"].diff()),
            ]
        )

        df["MomentumConsensus"] = np.nanmean(consensus, axis=1).astype(np.float32)

        return df

    ##############################################################################
    # Momentum Regime
    ##############################################################################

    def _momentum_regime(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct compact momentum regime features.

        Produces:
            MomentumStrength
            MomentumAgreement
            MomentumPersistence
            MomentumStability
            MomentumRegimeScore
        """

        ##################################################################
        # 1. Momentum Strength
        ##################################################################

        strength_components = np.column_stack(
            [
                df["RSI_5"] / 100.0,
                df["RSI_7"] / 100.0,
                np.tanh(df["ROC_3"] / 10.0),
                np.tanh(df["ROC_5"] / 10.0),
                np.tanh(df["MOM_5"] / (df[CLOSE] + EPS)),
                np.tanh(df["MOM_10"] / (df[CLOSE] + EPS)),
                df["STOCH_K_14"] / 100.0,
            ]
        )

        df["MomentumStrength"] = np.nanmean(strength_components, axis=1).astype(
            np.float32
        )

        ##################################################################
        # 2. Momentum Agreement
        ##################################################################

        direction = np.column_stack(
            [
                np.sign(df["RSI_5"] - 50.0),
                np.sign(df["RSI_7"] - 50.0),
                np.sign(df["ROC_3"]),
                np.sign(df["ROC_5"]),
                np.sign(df["MOM_5"]),
                np.sign(df["MOM_10"]),
                np.sign(df["STOCH_K_14"] - 50.0),
            ]
        )

        df["MomentumAgreement"] = np.abs(np.nanmean(direction, axis=1)).astype(
            np.float32
        )

        ##################################################################
        # 3. Momentum Persistence
        ##################################################################

        improving = np.column_stack(
            [
                (df["RSI_5"].diff() > 0).astype(np.float32),
                (df["RSI_7"].diff() > 0).astype(np.float32),
                (df["ROC_3"].diff() > 0).astype(np.float32),
                (df["ROC_5"].diff() > 0).astype(np.float32),
                (df["MOM_5"].diff() > 0).astype(np.float32),
                (df["MOM_10"].diff() > 0).astype(np.float32),
                (df["STOCH_K_14"].diff() > 0).astype(np.float32),
            ]
        )

        df["MomentumPersistence"] = np.nanmean(improving, axis=1).astype(np.float32)

        ##################################################################
        # 4. Momentum Stability
        ##################################################################

        variability = np.column_stack(
            [
                df["RSI_5"].rolling(10).std(),
                df["ROC_3"].rolling(10).std(),
                df["MOM_5"].rolling(10).std(),
                df["STOCH_K_14"].rolling(10).std(),
            ]
        )

        volatility = np.nanmean(variability, axis=1)

        df["MomentumStability"] = (1.0 / (1.0 + volatility)).astype(np.float32)

        ##################################################################
        # 5. Composite Regime Score
        ##################################################################

        regime = (
            0.35 * df["MomentumStrength"]
            + 0.25 * df["MomentumAgreement"]
            + 0.20 * df["MomentumPersistence"]
            + 0.20 * df["MomentumStability"]
        )

        df["MomentumRegimeScore"] = regime.clip(0.0, 1.0).astype(np.float32)

        return df

    ##############################################################################
    # Momentum Intelligence
    ##############################################################################

    def _momentum_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        High-level momentum intelligence features.

        Produces five meta-features:

            MomentumConfidence
            MomentumQuality
            MomentumExhaustion
            MomentumTiming
            MomentumCompositeScore
        """

        ##################################################################
        # 1. Momentum Confidence
        ##################################################################

        confidence = (
            0.40 * df["MomentumStrength"]
            + 0.30 * df["MomentumAgreement"]
            + 0.30 * df["MomentumPersistence"]
        )

        df["MomentumConfidence"] = confidence.clip(0.0, 1.0).astype(np.float32)

        ##################################################################
        # 2. Momentum Quality
        ##################################################################

        quality = (
            df["MomentumStrength"] * df["MomentumAgreement"] * df["MomentumStability"]
        )

        df["MomentumQuality"] = quality.clip(0.0, 1.0).astype(np.float32)

        ##################################################################
        # 3. Momentum Exhaustion
        ##################################################################

        overbought = (
            (df["RSI_5"] > 70).astype(np.float32)
            + (df["RSI_7"] > 70).astype(np.float32)
            + (df["STOCH_K_14"] > 80).astype(np.float32)
        ) / 3.0

        divergence = (
            np.abs(df["RSI5_PriceDivergence"])
            + np.abs(df["RSI7_PriceDivergence"])
            + np.abs(df["STOCH_PriceDivergence"])
        ) / 3.0

        divergence = np.tanh(divergence)

        exhaustion = 0.50 * overbought + 0.50 * divergence

        df["MomentumExhaustion"] = exhaustion.clip(0.0, 1.0).astype(np.float32)

        ##################################################################
        # 4. Momentum Timing
        ##################################################################

        timing = df["MomentumConfidence"] * (1.0 - df["MomentumExhaustion"])

        df["MomentumTiming"] = timing.clip(0.0, 1.0).astype(np.float32)

        ##################################################################
        # 5. Final Composite Score
        ##################################################################

        composite = (
            0.35 * df["MomentumConfidence"]
            + 0.30 * df["MomentumQuality"]
            + 0.20 * df["MomentumTiming"]
            + 0.15 * (1.0 - df["MomentumExhaustion"])
        )

        df["MomentumCompositeScore"] = composite.clip(0.0, 1.0).astype(np.float32)

        return df


