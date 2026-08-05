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
    FeatureMetadata,
)
from .configuration import resolve_feature_config, validate_common_config

EPS = 1e-10


@dataclass(frozen=True, slots=True)
class MomentumConfig:
    """Execution and output policy for momentum features."""

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    feature_prefix: str = "Momentum"

    def __post_init__(self) -> None:
        validate_common_config(self)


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

    def __init__(self, config: MomentumConfig | None = None) -> None:
        self._config = resolve_feature_config(config, MomentumConfig)
        self.config = self._config
        super().__init__(
            FeatureMetadata(
                name="MomentumFeatures",
                category="momentum",
                description="Momentum feature generator.",
                feature_prefix=self._config.feature_prefix,
                tags=("price", "momentum", "oscillator"),
            ),
            configuration=self._config,
        )

        self._indicator_columns: list[str] = []

    ##########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)
        data = df.copy() if self.config.copy else df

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

        if self.config.fillna:
            data = data.replace([np.inf, -np.inf], np.nan)

        return self.finalize_frame(data, source_columns)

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

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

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

        weighted_close = (h + l + 2.0 * c) / 4.0

        returns = c.pct_change()

        log_returns = np.log(c / c.shift(1))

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
            raise ValueError("window must be >= 2")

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

        return series.rolling(window).rank(pct=True)

    ##########################################################################

    @staticmethod
    def rolling_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        mean = series.rolling(window).mean()

        std = series.rolling(window).std()

        return (series - mean) / (std + EPS)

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

            return ((x - x_mean) * (y - y_mean)).sum() / denominator

        return series.rolling(window).apply(_calc, raw=True)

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
        """Causally min-max normalize against observations available so far."""
        minimum = series.expanding(min_periods=1).min()

        maximum = series.expanding(min_periods=1).max()

        return (series - minimum) / (maximum - minimum + EPS)

    ##########################################################################

    @staticmethod
    def minmax(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        low = series.rolling(window).min()

        high = series.rolling(window).max()

        return (series - low) / (high - low + EPS)

    ##########################################################################

    @staticmethod
    def robust_zscore(
        series: pd.Series,
        window: int,
    ) -> pd.Series:

        median = series.rolling(window).median()

        mad = (series - median).abs().rolling(window).median()

        return (series - median) / (1.4826 * mad + EPS)

    ##########################################################################

    @staticmethod
    def binary(
        score: pd.Series,
        threshold: float = 0.7,
    ) -> pd.Series:

        return (score >= threshold).astype(np.int8)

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
            self.add_feature(
                df=df,
                name=f"RSI_{period}",
                values=pd.Series(
                    ta.rsi(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
            )

        ###############################################################
        # ROC
        ###############################################################

        for period in ROC_PERIODS:
            self.add_feature(
                df=df,
                name=f"ROC_{period}",
                values=pd.Series(
                    ta.roc(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
            )

        ###############################################################
        # MOM
        ###############################################################

        for period in MOM_PERIODS:
            self.add_feature(
                df=df,
                name=f"MOM_{period}",
                values=pd.Series(
                    ta.mom(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
            )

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

        self.add_feature(
            df=df,
            name="STOCH_K_14",
            values=pd.Series(stoch.iloc[:, 0].astype(np.float32), index=df.index),
        )

        self.add_feature(
            df=df,
            name="STOCH_D_14",
            values=pd.Series(stoch.iloc[:, 1].astype(np.float32), index=df.index),
        )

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

        self.add_feature(
            df=df,
            name=f"{prefix}_Slope",
            values=pd.Series(x.diff().astype(np.float32), index=df.index),
        )

        ##################################################################
        # Second derivative
        ##################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_Acceleration",
            values=pd.Series(x.diff().diff().astype(np.float32), index=df.index),
        )

        ##################################################################
        # EMA
        ##################################################################

        for span in EMA_WINDOWS:
            ema = x.ewm(
                span=span,
                adjust=False,
            ).mean()

            self.add_feature(
                df=df,
                name=f"{prefix}_EMA{span}",
                values=pd.Series(ema.astype(np.float32), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"{prefix}_DistanceEMA{span}",
                values=pd.Series((x - ema).astype(np.float32), index=df.index),
            )

        ##################################################################
        # Linear regression slope
        ##################################################################

        self.add_feature(
            df=df,
            name=f"{prefix}_TrendSlope",
            values=pd.Series(
                self.slope(x, SLOPE_WINDOW).astype(np.float32), index=df.index
            ),
        )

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

            self.add_feature(
                df=df,
                name=f"{prefix}_Mean{window}",
                values=pd.Series(mean.astype(np.float32), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"{prefix}_Std{window}",
                values=pd.Series(std.astype(np.float32), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"{prefix}_Min{window}",
                values=pd.Series(minimum.astype(np.float32), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"{prefix}_Max{window}",
                values=pd.Series(maximum.astype(np.float32), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"{prefix}_Range{window}",
                values=pd.Series(rng.astype(np.float32), index=df.index),
            )

            ##############################################################
            # Z-score
            ##############################################################

            self.add_feature(
                df=df,
                name=f"{prefix}_ZScore{window}",
                values=pd.Series(
                    ((x - mean) / (std + EPS)).astype(np.float32), index=df.index
                ),
            )

            ##############################################################
            # Min-Max Position
            ##############################################################

            self.add_feature(
                df=df,
                name=f"{prefix}_Position{window}",
                values=pd.Series(
                    ((x - minimum) / (rng + EPS)).astype(np.float32), index=df.index
                ),
            )

            ##############################################################
            # Percentile
            ##############################################################

            self.add_feature(
                df=df,
                name=f"{prefix}_Percentile{window}",
                values=pd.Series(
                    roll.rank(pct=True).astype(np.float32), index=df.index
                ),
            )

            ##############################################################
            # Distance to Mean
            ##############################################################

            self.add_feature(
                df=df,
                name=f"{prefix}_DistanceMean{window}",
                values=pd.Series((x - mean).astype(np.float32), index=df.index),
            )

            ##############################################################
            # Rolling Volatility
            ##############################################################

            self.add_feature(
                df=df,
                name=f"{prefix}_Volatility{window}",
                values=pd.Series(
                    (std / (mean.abs() + EPS)).astype(np.float32), index=df.index
                ),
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

        self.add_feature(
            df=df,
            name="RSI5_Overbought",
            values=pd.Series((rsi5 >= 70).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="RSI5_Oversold",
            values=pd.Series((rsi5 <= 30).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="RSI5_BullZone",
            values=pd.Series((rsi5 > 50).astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name="RSI5_NearExtreme",
            values=pd.Series(
                ((rsi5 >= 80) | (rsi5 <= 20)).astype(np.int8), index=df.index
            ),
        )

        ##############################################################
        # RSI 7
        ##############################################################

        rsi7 = df["RSI_7"]

        self.add_feature(
            df=df,
            name="RSI7_Overbought",
            values=pd.Series((rsi7 >= 70).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="RSI7_Oversold",
            values=pd.Series((rsi7 <= 30).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="RSI7_BullZone",
            values=pd.Series((rsi7 > 50).astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name="RSI7_NearExtreme",
            values=pd.Series(
                ((rsi7 >= 80) | (rsi7 <= 20)).astype(np.int8), index=df.index
            ),
        )

        ##############################################################
        # Stochastic
        ##############################################################

        k = df["STOCH_K_14"]
        d = df["STOCH_D_14"]

        self.add_feature(
            df=df,
            name="STOCH_Overbought",
            values=pd.Series((k >= 80).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="STOCH_Oversold",
            values=pd.Series((k <= 20).astype(np.int8), index=df.index),
        )

        bull_cross = (k > d) & (k.shift(1) <= d.shift(1))
        bear_cross = (k < d) & (k.shift(1) >= d.shift(1))

        self.add_feature(
            df=df,
            name="STOCH_BullCross",
            values=pd.Series(bull_cross.astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="STOCH_BearCross",
            values=pd.Series(bear_cross.astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name="STOCH_KAboveD",
            values=pd.Series((k > d).astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name="STOCH_Spread",
            values=pd.Series((k - d).astype(np.float32), index=df.index),
        )

        ##############################################################
        # ROC
        ##############################################################

        roc3 = df["ROC_3"]
        roc5 = df["ROC_5"]

        self.add_feature(
            df=df,
            name="ROC3_Positive",
            values=pd.Series((roc3 > 0).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name="ROC5_Positive",
            values=pd.Series((roc5 > 0).astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name="ROC3_Acceleration",
            values=pd.Series((roc3 > roc5).astype(np.int8), index=df.index),
        )

        roc5_median = roc5.rolling(20, min_periods=20).median()

        self.add_feature(
            df=df,
            name="ROC5_Strong",
            values=pd.Series((roc5 > roc5_median).astype(np.int8), index=df.index),
        )

        ##############################################################
        # Momentum
        ##############################################################

        mom5 = df["MOM_5"]
        mom10 = df["MOM_10"]

        self.add_feature(
            df=df,
            name="MOM_Bullish",
            values=pd.Series(
                ((mom5 > 0) & (mom10 > 0)).astype(np.int8), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="MOM_Acceleration",
            values=pd.Series((mom5 > mom10).astype(np.int8), index=df.index),
        )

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

        self.add_feature(
            df=df,
            name="RSI5_PriceDivergence",
            values=pd.Series(divergence(df["RSI_5"]), index=df.index),
        )

        self.add_feature(
            df=df,
            name="RSI7_PriceDivergence",
            values=pd.Series(divergence(df["RSI_7"]), index=df.index),
        )

        self.add_feature(
            df=df,
            name="STOCH_PriceDivergence",
            values=pd.Series(divergence(df["STOCH_K_14"]), index=df.index),
        )

        self.add_feature(
            df=df,
            name="ROC_PriceDivergence",
            values=pd.Series(divergence(df["ROC_3"]), index=df.index),
        )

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

        self.add_feature(
            df=df,
            name="MomentumConsensus",
            values=pd.Series(
                np.nanmean(consensus, axis=1).astype(np.float32), index=df.index
            ),
        )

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

        self.add_feature(
            df=df,
            name="MomentumStrength",
            values=pd.Series(
                np.nanmean(strength_components, axis=1).astype(np.float32),
                index=df.index,
            ),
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

        self.add_feature(
            df=df,
            name="MomentumAgreement",
            values=pd.Series(
                np.abs(np.nanmean(direction, axis=1)).astype(np.float32), index=df.index
            ),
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

        self.add_feature(
            df=df,
            name="MomentumPersistence",
            values=pd.Series(
                np.nanmean(improving, axis=1).astype(np.float32), index=df.index
            ),
        )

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

        self.add_feature(
            df=df,
            name="MomentumStability",
            values=pd.Series(
                (1.0 / (1.0 + volatility)).astype(np.float32), index=df.index
            ),
        )

        ##################################################################
        # 5. Composite Regime Score
        ##################################################################

        regime = (
            0.35 * df["MomentumStrength"]
            + 0.25 * df["MomentumAgreement"]
            + 0.20 * df["MomentumPersistence"]
            + 0.20 * df["MomentumStability"]
        )

        self.add_feature(
            df=df,
            name="MomentumRegimeScore",
            values=pd.Series(regime.clip(0.0, 1.0).astype(np.float32), index=df.index),
        )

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

        self.add_feature(
            df=df,
            name="MomentumConfidence",
            values=pd.Series(
                confidence.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        ##################################################################
        # 2. Momentum Quality
        ##################################################################

        quality = (
            df["MomentumStrength"] * df["MomentumAgreement"] * df["MomentumStability"]
        )

        self.add_feature(
            df=df,
            name="MomentumQuality",
            values=pd.Series(quality.clip(0.0, 1.0).astype(np.float32), index=df.index),
        )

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

        self.add_feature(
            df=df,
            name="MomentumExhaustion",
            values=pd.Series(
                exhaustion.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        ##################################################################
        # 4. Momentum Timing
        ##################################################################

        timing = df["MomentumConfidence"] * (1.0 - df["MomentumExhaustion"])

        self.add_feature(
            df=df,
            name="MomentumTiming",
            values=pd.Series(timing.clip(0.0, 1.0).astype(np.float32), index=df.index),
        )

        ##################################################################
        # 5. Final Composite Score
        ##################################################################

        composite = (
            0.35 * df["MomentumConfidence"]
            + 0.30 * df["MomentumQuality"]
            + 0.20 * df["MomentumTiming"]
            + 0.15 * (1.0 - df["MomentumExhaustion"])
        )

        self.add_feature(
            df=df,
            name="MomentumCompositeScore",
            values=pd.Series(
                composite.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        return df
