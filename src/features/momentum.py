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
    """
    Configuration of the Momentum feature engine.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ##############################################################################
    # Indicator Parameters
    ##############################################################################

    rsi_periods: tuple[int, ...] = (5, 7)
    roc_periods: tuple[int, ...] = (3, 5)
    mom_periods: tuple[int, ...] = (5, 10)
    stoch_period: int = 14
    stoch_signal: int = 3

    ##############################################################################
    # Dynamics Configuration
    ##############################################################################

    dynamics_windows: tuple[int, ...] = (10, 20)
    ema_windows: tuple[int, ...] = (5, 10)
    slope_window: int = 5

    ##############################################################################
    # Divergence Configuration
    ##############################################################################

    divergence_window: int = 5

    def __post_init__(self) -> None:
        validate_common_config(self)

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

    def __init__(
            self, 
            config: MomentumConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, MomentumConfig)
        
        feature_metadata = FeatureMetadata(
                name="MomentumFeatures",
                category="momentum",
                description="Momentum feature generator.",
                feature_prefix="Momentum",
                tags=("price", "momentum", "oscillator"),
            )
        
        super().__init__(
            feature_metadata,
            configuration=self._config,
        )

    ##########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """
        Generate all Momentum features.
        """

        if not self.enabled:
            return df


        self._validate_input(df)

        cache = self._build_cache(df)

        ###################################################################
        # Future Generation iterations
        ###################################################################

        self._classical_indicators(df)
        self._indicator_dynamics(df)
        self._oscillator_intelligence(df)
        self._momentum_divergence(df)
        self._momentum_regime(df)
        self._momentum_intelligence(df)

        if self._config.fillna:
            df[self.generated_features] = df[self.generated_features].replace([np.inf, -np.inf], np.nan)

        return df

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
            log_returns=pd.Series(log_returns, index=df.index),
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
    ) -> None:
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

        for period in self._config.rsi_periods:
            self.add_feature(
                df=df,
                name="RSI",
                values=pd.Series(
                    ta.rsi(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
                postfix=str(period),
            )

        ###############################################################
        # ROC
        ###############################################################

        for period in self._config.roc_periods:
            self.add_feature(
                df=df,
                name="ROC",
                values=pd.Series(
                    ta.roc(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
                postfix=str(period),
            )

        ###############################################################
        # MOM
        ###############################################################

        for period in self._config.mom_periods:
            self.add_feature(
                df=df,
                name="MOM",
                values=pd.Series(
                    ta.mom(close=df[CLOSE], length=period).astype(np.float32),
                    index=df.index,
                ),
                postfix=str(period),
            )

        ###############################################################
        # STOCHASTIC
        ###############################################################

        stoch = ta.stoch(
            high=df[HIGH],
            low=df[LOW],
            close=df[CLOSE],
            k=self._config.stoch_period,
            d=self._config.stoch_signal,
            smooth_k=3,
        )

        self.add_feature(
            df=df,
            name="STOCH_K",
            values=pd.Series(stoch.iloc[:, 0].astype(np.float32), index=df.index),
            postfix=str(self._config.stoch_period),
        )

        self.add_feature(
            df=df,
            name="STOCH_D",
            values=pd.Series(stoch.iloc[:, 1].astype(np.float32), index=df.index),
            postfix=str(self._config.stoch_signal),
        )


    ##############################################################################
    # Indicator Dynamics
    ##############################################################################

    def _indicator_dynamics(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Automatically generate dynamics features for all
        momentum indicators produced in Iteration 2.
        """

        indicator_columns = self.generated_features

        for column in indicator_columns:
            self._add_indicator_dynamics(
                df=df,
                column=column,
                prefix=column.partition('_')[2],
            )

        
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

        for span in self._config.ema_windows:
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
                self.slope(x, self._config.slope_window).astype(np.float32),
                index=df.index
            ),
        )

        ##################################################################
        # Rolling statistics
        ##################################################################

        for window in self._config.dynamic_windows:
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
    ) -> None:
        ##############################################################
        # RSI
        ##############################################################

        for period in self._config.rsi_periods:

            rsi = self.get_feature(
                df=df,
                name="RSI",
                postfix=str(period),
            )

            self.add_feature(
                df=df,
                name=f"RSI{period}_Overbought",
                values=pd.Series((rsi >= 70).astype(np.int8), index=df.index),
            )
            self.add_feature(
                df=df,
                name=f"RSI{period}_Oversold",
                values=pd.Series((rsi <= 30).astype(np.int8), index=df.index),
            )
            self.add_feature(
                df=df,
                name=f"RSI{period}_BullZone",
                values=pd.Series((rsi > 50).astype(np.int8), index=df.index),
            )

            self.add_feature(
                df=df,
                name=f"RSI{period}_NearExtreme",
                values=pd.Series(
                    ((rsi >= 80) | (rsi <= 20)).astype(np.int8),
                    index=df.index
                ),
            )

        ##############################################################
        # Stochastic
        ##############################################################

        k = self.get_feature(df,"STOCH_K", str(self._config.stoch_period))
        d = self.get_feature(df,"STOCH_D", str(self._config.stoch_signal))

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

        fast_period = min(self._config.roc_periods)
        slow_period = max(self._config.roc_periods)
        
        roc_fast = self.get_feature(
            df=df,
            name="ROC",
            postfix=str(fast_period),
        )
        
        roc_slow = self.get_feature(
            df=df,
            name="ROC",
            postfix=str(slow_period),
        )

        self.add_feature(
            df=df,
            name=f"ROC{fast_period}_Positive",
            values=pd.Series((roc_fast > 0).astype(np.int8), index=df.index),
        )
        self.add_feature(
            df=df,
            name=f"ROC{slow_period}_Positive",
            values=pd.Series((roc_slow > 0).astype(np.int8), index=df.index),
        )

        self.add_feature(
            df=df,
            name=f"ROC{fast_period}_Acceleration",
            values=pd.Series((roc_fast > roc_slow).astype(np.int8), index=df.index),
        )

        roc_slow_median = roc_slow.rolling(20, min_periods=20).median()

        self.add_feature(
            df=df,
            name=f"ROC{slow_period}_Strong",
            values=pd.Series((roc_slow > roc_slow_median).astype(np.int8), index=df.index),
        )

        ##############################################################
        # Momentum
        ##############################################################

        fast_period = min(self._config.mom_periods)
        slow_period = max(self._config.mom_periods)

        mom_fast = self.get_feature(
            df=df,
            name="MOM",
            postfix=str(fast_period),
        )

        mom_slow = self.get_feature(
            df=df,
            name="MOM",
            postfix=str(slow_period),
        )

        self.add_feature(
            df=df,
            name="MOM_Bullish",
            values=pd.Series(
                ((mom_fast > 0) & (mom_slow > 0)).astype(np.int8), index=df.index
            ),
        )

        self.add_feature(
            df=df,
            name="MOM_Acceleration",
            values=pd.Series((mom_fast > mom_slow).astype(np.int8), index=df.index),
        )


    ##############################################################################
    # Momentum Divergence
    ##############################################################################

    def _momentum_divergence(
        self,
        df: pd.DataFrame,
    ) -> None:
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
            self._config.divergence_window,
        )

        price_scale = price_slope.abs().rolling(20, min_periods=5).mean() + EPS

        price_norm = price_slope / price_scale

        # ------------------------------------------------------------------
        # Helper function
        # ------------------------------------------------------------------

        def divergence(series: pd.Series) -> pd.Series:
            osc_slope = self.slope(
                series,
                self._config.divergence_window,
            )

            osc_scale = osc_slope.abs().rolling(20, min_periods=5).mean() + EPS

            osc_norm = osc_slope / osc_scale

            return (osc_norm - price_norm).astype(np.float32)

        # ------------------------------------------------------------------
        # Divergence Features
        # ------------------------------------------------------------------

        for period in self._config.rsi_periods:
            rsi = self.get_feature(
                df=df,
                name="RSI",
                postfix=str(period),
            )
            self.add_feature(
                df=df,
                name=f"RSI{period}_PriceDivergence",
                values=pd.Series(divergence(rsi), index=df.index),
            )
        
        for period in self._config.roc_periods:
            roc = self.get_feature(
                df=df,
                name="ROC",
                postfix=str(period),
            )

            self.add_feature(
                df=df,
                name=f"ROC{period}_PriceDivergence",
                values=pd.Series(divergence(roc), index=df.index),
            )
            
        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
            postfix=str(self._config.stoch_period),
        )
        self.add_feature(
            df=df,
            name="STOCH_PriceDivergence",
            values=pd.Series(divergence(stoch_k), index=df.index),
        )

        # ------------------------------------------------------------------
        # Momentum Consensus
        # ------------------------------------------------------------------
        
        fast_rsi = self.get_feature(
            df=df,
            name="RSI",
            postfix=str(min(self._config.rsi_periods)),
        )
        fast_roc = self.get_feature(
            df=df,
            name="ROC",
            postfix=str(min(self._config.roc_periods)),
        )
        fast_mom = self.get_feature(
            df=df,
            name="MOM",
            postfix=str(min(self._config.mom_periods)),
        )

        consensus = np.column_stack(
            [
                np.sign(fast_rsi.diff()),
                np.sign(fast_roc),
                np.sign(fast_mom),
                np.sign(stoch_k.diff()),
            ]
        )

        self.add_feature(
            df=df,
            name="MomentumConsensus",
            values=pd.Series(
                np.nanmean(consensus, axis=1).astype(np.float32), index=df.index
            ),
        )


    ##############################################################################
    # Momentum Regime
    ##############################################################################

    def _momentum_regime(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Construct compact momentum regime features.

        Produces:
            MomentumStrength
            MomentumAgreement
            MomentumPersistence
            MomentumStability
            MomentumRegimeScore
        """

        rsi_fast = self.get_feature(df, "RSI", str(min(self._config.rsi_periods)))
        rsi_slow = self.get_feature(df, "RSI", str(max(self._config.rsi_periods)))
        roc_fast = self.get_feature(df, "ROC", str(min(self._config.roc_periods))) 
        roc_slow = self.get_feature(df, "ROC", str(max(self._config.roc_periods)))
        mom_fast = self.get_feature(df, "MOM", str(min(self._config.mom_periods)))
        mom_slow = self.get_feature(df, "MOM", str(max(self._config.mom_periods)))
        stoch_k = self.get_feature(df, "STOCH_k", str(self._config.stoch_period))

        ##################################################################
        # 1. Momentum Strength
        ##################################################################
        
        strength_components = np.column_stack(
            [
                rsi_fast / 100.0,
                rsi_slow / 100.0,
                np.tanh(roc_fast / 10.0),
                np.tanh(roc_slow / 10.0),
                np.tanh(mom_fast / (df[CLOSE] + EPS)),
                np.tanh(mom_slow / (df[CLOSE] + EPS)),
                stoch_k / 100.0,
            ]
        )

        momentum_strength = pd.Series(
            np.nanmean(strength_components, axis=1).astype(np.float32),
            index=df.index,
        )
        self.add_feature(
            df=df,
            name="MomentumStrength",
            values=momentum_strength,
        )

        ##################################################################
        # 2. Momentum Agreement
        ##################################################################

        direction = np.column_stack(
            [
                np.sign(rsi_fast - 50.0),
                np.sign(rsi_slow - 50.0),
                np.sign(roc_fast),
                np.sign(roc_slow),
                np.sign(mom_fast),
                np.sign(mom_slow),
                np.sign(stoch_k - 50.0),
            ]
        )

        momentum_agreement = pd.Series(
            np.abs(np.nanmean(direction, axis=1)).astype(np.float32), 
            index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumAgreement",
            values=momentum_agreement,
        )

        ##################################################################
        # 3. Momentum Persistence
        ##################################################################

        improving = np.column_stack(
            [
                (rsi_fast.diff() > 0).astype(np.float32),
                (rsi_slow.diff() > 0).astype(np.float32),
                (roc_fast.diff() > 0).astype(np.float32),
                (roc_slow.diff() > 0).astype(np.float32),
                (mom_fast.diff() > 0).astype(np.float32),
                (mom_slow.diff() > 0).astype(np.float32),
                (stoch_k.diff() > 0).astype(np.float32),
            ]
        )

        momentum_persistence = pd.Series(
            np.nanmean(improving, axis=1).astype(np.float32), 
            index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumPersistence",
            values=momentum_persistence,
        )

        ##################################################################
        # 4. Momentum Stability
        ##################################################################

        variability = np.column_stack(
            [
                rsi_fast.rolling(10).std(),
                roc_fast.rolling(10).std(),
                mom_fast.rolling(10).std(),
                stoch_k.rolling(10).std(),
            ]
        )

        volatility = np.nanmean(variability, axis=1)

        momentum_stability = pd.Series(
            (1.0 / (1.0 + volatility)).astype(np.float32), 
            index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumStability",
            values=momentum_stability,
        )

        ##################################################################
        # 5. Composite Regime Score
        ##################################################################

        regime = (
            0.35 * momentum_strength
            + 0.25 * momentum_agreement
            + 0.20 * momentum_persistence
            + 0.20 * momentum_stability
        )

        self.add_feature(
            df=df,
            name="MomentumRegimeScore",
            values=pd.Series(regime.clip(0.0, 1.0).astype(np.float32), index=df.index),
        )

        
    ##############################################################################
    # Momentum Intelligence
    ##############################################################################

    def _momentum_intelligence(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        High-level momentum intelligence features.

        Produces five meta-features:

            MomentumConfidence
            MomentumQuality
            MomentumExhaustion
            MomentumTiming
            MomentumCompositeScore
        """
        
        rsi_fast = self.get_feature(df, "RSI", str(min(self._config.rsi_periods)))
        rsi_slow = self.get_feature(df, "RSI", str(max(self._config.rsi_periods)))
        roc_fast = self.get_feature(df, "ROC", str(min(self._config.roc_periods))) 
        roc_slow = self.get_feature(df, "ROC", str(max(self._config.roc_periods)))
        mom_fast = self.get_feature(df, "MOM", str(min(self._config.mom_periods)))
        mom_slow = self.get_feature(df, "MOM", str(max(self._config.mom_periods)))
        stoch_k = self.get_feature(df, "STOCH_k", str(self._config.stoch_period))

        momentum_strength = self.get_feature(df, "MomentumStrength")
        momentum_agreement = self.get_feature(df, "MomentumAgreement")
        momentum_persistence = self.get_feature(df, "MomentumPersistence")
        momentum_stability = self.get_feature(df, "MomentumStability")

        rsi_fast_price_divergence = self.get_feature(df, f"RSI{min(self._config.rsi_periods)}_PriceDivergence")
        rsi_slow_price_divergence = self.get_feature(df, f"RSI{max(self._config.rsi_periods)}_PriceDivergence")
        stoch_price_divergence = self.get_feature(df, "STOCH_PriceDivergence")

        ##################################################################
        # 1. Momentum Confidence
        ##################################################################

        confidence = (
            0.40 * momentum_strength
            + 0.30 * momentum_agreement
            + 0.30 * momentum_persistence
        )

        momentum_confidence = pd.Series(
            confidence.clip(0.0, 1.0).astype(np.float32), index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumConfidence",
            values=momentum_confidence,
        )

        ##################################################################
        # 2. Momentum Quality
        ##################################################################

        quality = (
            momentum_strength * momentum_agreement * momentum_stability
        )

        momentum_quality = pd.Series(
            quality.clip(0.0, 1.0).astype(np.float32), index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumQuality",
            values=momentum_quality,
        )

        ##################################################################
        # 3. Momentum Exhaustion
        ##################################################################

        overbought = (
            (rsi_fast > 70).astype(np.float32)
            + (rsi_slow > 70).astype(np.float32)
            + (stoch_k > 80).astype(np.float32)
        ) / 3.0

        divergence = (
            np.abs(rsi_fast_price_divergence)
            + np.abs(rsi_slow_price_divergence)
            + np.abs(stoch_price_divergence)
        ) / 3.0

        divergence = np.tanh(divergence)

        exhaustion = 0.50 * overbought + 0.50 * divergence

        momentum_exhaustion = pd.Series(
            exhaustion.clip(0.0, 1.0).astype(np.float32), index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumExhaustion",
            values=momentum_exhaustion,
        )

        ##################################################################
        # 4. Momentum Timing
        ##################################################################

        timing = momentum_confidence * (1.0 - momentum_exhaustion)

        momentum_timing = pd.Series(
            timing.clip(0.0, 1.0).astype(np.float32), index=df.index
        )
        self.add_feature(
            df=df,
            name="MomentumTiming",
            values=momentum_timing,
        )

        ##################################################################
        # 5. Final Composite Score
        ##################################################################

        composite = (
            0.35 * momentum_confidence
            + 0.30 * momentum_quality
            + 0.20 * momentum_timing
            + 0.15 * (1.0 - momentum_exhaustion)
        )

        self.add_feature(
            df=df,
            name="MomentumCompositeScore",
            values=pd.Series(
                composite.clip(0.0, 1.0).astype(np.float32), index=df.index
            ),
        )

        
