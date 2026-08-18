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
    HIGH,
    LOW,
    CLOSE,
)

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)
from .configuration import resolve_feature_config, validate_common_config

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class MomentumConfig:
    """
    Configuration of the Momentum feature engine.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    int_dtype: str = "int8"

    strict_range_validation: bool = False

    ##############################################################################
    # Indicator Parameters
    ##############################################################################

    rsi_lengths: tuple[int, ...] = (5, 7)
    roc_lengths: tuple[int, ...] = (3, 5)

    momentum_lengths: tuple[int, ...] = (5, 10)

    stochastic_k: int = 14
    stochastic_d: int = 3
    stochastic_smooth_k: int = 3


    ##############################################################################
    # Dynamics Configuration
    ##############################################################################

    dynamic_windows: tuple[int, ...] = (10, 20)
    ema_windows: tuple[int, ...] = (5, 10)
    slope_window: int = 5

    ##############################################################################
    # Oscillator intelligence
    ##############################################################################

    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0

    rsi_extreme_high: float = 80.0
    rsi_extreme_low: float = 20.0

    stochastic_overbought: float = 80.0
    stochastic_oversold: float = 20.0

    oscillator_baseline: float = 50.0

    # ------------------------------------------------------------------
    # Iteration 5: Divergence
    # ------------------------------------------------------------------

    divergence_window: int = 5
    divergence_normalization_window: int = 20

    # ------------------------------------------------------------------
    # Iteration 6: Momentum regime
    # ------------------------------------------------------------------

    regime_window: int = 10

    # ------------------------------------------------------------------
    # Iteration 7: Momentum intelligence
    # ------------------------------------------------------------------

    intelligence_window: int = 10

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
    median_price: pd.Series
    weighted_close: pd.Series

##############################################################################
# Feature Generator
##############################################################################

class MomentumFeatures(BaseFeatureGenerator):
    """
    Production-quality momentum feature generator.

    All output columns are generated through
    BaseFeatureGenerator._add_feature().

    Consequently all momentum features automatically receive:

        - the Momentum_ prefix
        - standardized dtype conversion
        - infinity -> NaN conversion
        - duplicate protection
        - range validation
        - generated-feature tracking

    Generated features should be retrieved through:

        self.get_feature(...)
        self.get_features(...)

    rather than directly referring to prefixed DataFrame column names.
    """

    def __init__(
            self, 
            config: MomentumConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, MomentumConfig)
        
        feature_metadata = FeatureMetadata(
                name="MomentumFeatures",
                category="momentum",
                description="Momentum feature generator.",
                feature_prefix="MOM",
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

        if not self._config.enabled:
            return df

        if context is None:
            context = FeatureContext()

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        cache = get_shared_feature_cache(data, context)

        ###################################################################
        # Future Generation iterations
        ###################################################################

        data = self._classical_indicators(data, cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._indicator_dynamics(data)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._oscillator_intelligence(data)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._momentum_divergence(data, cache)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._momentum_regime(data)
        self.flush_feature_batch(data, continue_batch=True)

        data = self._momentum_intelligence(data)

        return self.finalize_frame(data, source_columns)

    ##########################################################################
    # Cache
    ##########################################################################

    @staticmethod
    def _build_cache(df: pd.DataFrame) -> MomentumCache:
        h = df[HIGH]
        low = df[LOW]
        c = df[CLOSE]


        median = (h + low) / 2.0

        weighted_close = (h + low + 2.0 * c) / 4.0


        return MomentumCache(
            median_price=median,
            weighted_close=weighted_close,
        )

    ##########################################################################
    # Utilities
    ##########################################################################

    @staticmethod
    def _find_pandas_ta_column(
        dataframe: pd.DataFrame,
        prefix: str,
    ) -> str:
        """
        Locate a pandas-ta output column by semantic prefix.

        This avoids depending on the exact parameter-dependent suffix generated
        by pandas-ta.

        Examples
        --------
        STOCHk_14_3_3
        STOCHd_14_3_3
        """

        matches = [
            column
            for column in dataframe.columns
            if str(column).lower().startswith(prefix.lower())
        ]

        if not matches:
            raise RuntimeError(
                f"Could not locate pandas-ta column beginning with "
                f"'{prefix}'. Available columns: "
                f"{list(dataframe.columns)}"
            )

        if len(matches) > 1:
            raise RuntimeError(
                f"Multiple pandas-ta columns matched '{prefix}': {matches}"
            )

        return matches[0]

    ###############################################################################
    # Iteration 2
    # Classical Momentum Indicators
    ###############################################################################

    def _classical_indicators(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate the base classical momentum indicators using pandas-ta.

        Generated logical feature names
        -------------------------------
        RSI + postfix 5
        RSI + postfix 7

        ROC + postfix 3
        ROC + postfix 5

        MOM + postfix 5
        MOM + postfix 10

        STOCH_K + postfix 14
        STOCH_D + postfix 14

        Because BaseFeatureGenerator supplies the feature prefix,
        the physical DataFrame columns become:

            Momentum_RSI5
            Momentum_RSI7
            Momentum_ROC3
            Momentum_ROC5
            Momentum_MOM5
            Momentum_MOM10
            Momentum_STOCH_K14
            Momentum_STOCH_D14

        Notes
        -----
        Standard indicator computation is delegated to pandas-ta.
        All insertion into the DataFrame is delegated to `_add_feature()`.
        """

        config = self._config

        ###########################################################################
        # RSI
        ###########################################################################

        for length in config.rsi_lengths:
            values = ta.rsi(
                close=cache.close,
                length=length,
            )

            self._add_feature(
                df=df,
                name="RSI",
                postfix=str(length),
                values=values,
                valid_range=(0.0, 100.0)
            )

        ###########################################################################
        # Rate of Change
        ###########################################################################

        for length in config.roc_lengths:
            values = ta.roc(
                close=cache.close,
                length=length,
            )

            self._add_feature(
                df=df,
                name="ROC",
                postfix=str(length),
                values=values,
            )

        ###########################################################################
        # Momentum
        ###########################################################################

        for length in config.momentum_lengths:
            values = ta.mom(
                close=cache.close,
                length=length,
            )

            self._add_feature(
                df=df,
                name="MOM",
                postfix=str(length),
                values=values,
            )

        ###########################################################################
        # Stochastic Oscillator
        ###########################################################################

        stochastic = ta.stoch(
            high=cache.high,
            low=cache.low,
            close=cache.close,
            k=config.stochastic_k,
            d=config.stochastic_d,
            smooth_k=config.stochastic_smooth_k,
        )

        if stochastic is None or stochastic.empty:
            raise RuntimeError(
                "pandas-ta failed to calculate the Stochastic oscillator."
            )

        stoch_k_column = self._find_pandas_ta_column(
            dataframe=stochastic,
            prefix="STOCHk",
        )

        stoch_d_column = self._find_pandas_ta_column(
            dataframe=stochastic,
            prefix="STOCHd",
        )

        stoch_k = stochastic[stoch_k_column]

        stoch_d = stochastic[stoch_d_column]

        self._add_feature(
            df=df,
            name="STOCH_K",
            values=stoch_k,
            valid_range=(0.0, 100.0),
        )


        self._add_feature(
            df=df,
            name="STOCH_D",
            values=stoch_d,
            valid_range=(0.0, 100.0)
        )

        return df

    ###############################################################################
    # Iteration 3
    # Indicator Dynamics
    ###############################################################################

    def _indicator_dynamics(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate dynamic features for every base momentum indicator.

        The indicators themselves were generated in Iteration 2 and registered
        in ``self._indicator_specs``.

        Dynamic feature families
        ------------------------
        1. One-bar change
        2. Acceleration
        3. Relative change
        4. EMA smoothing
        5. Distance from EMA
        6. Rolling mean
        7. Rolling standard deviation
        8. Rolling min/max range
        9. Z-score
        10. Percentile
        11. Position inside trailing range
        12. Distance from rolling mean
        13. Linear-regression slope
        14. Linear-regression R²

        Notes
        -----
        All features are trailing and therefore contain no future information.
        """

        for length in self._config.rsi_lengths:
            rsi = self.get_feature(
                df=df,
                name="RSI",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=rsi,
                name="RSI",
                postfix=str(length),
            )
            
        for length in self._config.roc_lengths:
            roc = self.get_feature(
                df=df,
                name="ROC",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=roc,
                name="ROC",
                postfix=str(length),
            )
            
        for length in self._config.momentum_lengths:
            mom = self.get_feature(
                df=df,
                name="MOM",
                postfix=str(length),
            )

            self._add_single_indicator_dynamics(
                df=df,
                indicator=mom,
                name="MOM",
                postfix=str(length),
            )

        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
        )

        self._add_single_indicator_dynamics(
            df=df,
            indicator=stoch_k,
            name="STOCH_K",
        )

        stoch_d = self.get_feature(
            df=df,
            name="STOCH_D",
        )

        self._add_single_indicator_dynamics(
            df=df,
            indicator=stoch_d,
            name="STOCH_D",
        )
            

        return df

    ###############################################################################
    # Dynamics for One Indicator
    ###############################################################################

    def _add_single_indicator_dynamics(
        self,
        df: pd.DataFrame,
        indicator: pd.Series,
        name: str,
        postfix: str | None = None,
    ) -> None:
        """
        Generate the standard dynamic feature family for one momentum indicator.

        Parameters
        ----------
        df:
            Target dataframe.

        indicator:
            Base momentum indicator retrieved using ``get_feature()``.

        name:
            Logical base feature name, e.g. ``RSI`` or ``ROC``.

        postfix:
            Base indicator postfix, e.g. ``5``, ``7`` or ``14``.
        """

        config = self._config

        base_postfix = "" if postfix is None else str(postfix)

        ###########################################################################
        # 1. One-Bar Change
        ###########################################################################

        change = indicator.diff()

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Change1",
            values=change,
        )

        ###########################################################################
        # 2. Acceleration
        ###########################################################################

        acceleration = change.diff()

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Acceleration",
            values=acceleration,
        )

        ###########################################################################
        # 3. Relative Change
        ###########################################################################

        relative_change = change / (indicator.shift(1).abs() + EPS)

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_RelativeChange",
            values=relative_change,
        )

        ###########################################################################
        # 4. Direction
        ###########################################################################

        direction = np.sign(change)

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_Direction",
            values=direction,
            dtype=self._config.int_dtype,
            valid_range=(-1, 1),
        )

        ###########################################################################
        # 5. EMA-Based Dynamics
        ###########################################################################

        for span in config.ema_windows:
            ema = indicator.ewm(
                span=span,
                adjust=False,
                min_periods=span,
            ).mean()

            # --------------------------------------------------------------
            # EMA
            # --------------------------------------------------------------

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_EMA{span}",
                values=ema,
            )

            # --------------------------------------------------------------
            # Distance from EMA
            # --------------------------------------------------------------

            distance = indicator - ema

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceEMA{span}",
                values=distance,
            )

            # --------------------------------------------------------------
            # Normalized distance from EMA
            # --------------------------------------------------------------

            normalized_distance = distance / (ema.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceEMA{span}_Norm",
                values=normalized_distance,
            )

            # --------------------------------------------------------------
            # EMA slope
            # --------------------------------------------------------------

            ema_slope = ema.diff()

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_EMA{span}_Slope",
                values=ema_slope,
            )

        ###########################################################################
        # 6. Linear Trend
        ###########################################################################

        slope_window = config.slope_window

        trend_slope = utils.rolling_slope(
            indicator,
            slope_window,
        )

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendSlope{slope_window}",
            values=trend_slope,
        )

        ###########################################################################
        # 7. Linear Trend Quality - R²
        ###########################################################################

        trend_r2 = utils.rolling_r2(
            indicator,
            slope_window,
        )

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendR2_{slope_window}",
            values=trend_r2,
            valid_range=(0, 1),
        )

        ###########################################################################
        # 8. Signed Trend Quality
        #
        # Strong positive trend:
        #     positive slope + high R²
        #
        # Strong negative trend:
        #     negative slope + high R²
        ###########################################################################

        signed_trend_quality = np.sign(trend_slope) * trend_r2

        self._add_feature(
            df=df,
            name=name,
            postfix=f"{base_postfix}_TrendQuality{slope_window}",
            values=signed_trend_quality,
            valid_range=(-1, 1),
        )

        ###########################################################################
        # 9. Rolling Distribution Features
        ###########################################################################

        for window in config.dynamic_windows:
            rolling = indicator.rolling(
                window=window,
                min_periods=window,
            )

            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            rolling_min = rolling.min()
            rolling_max = rolling.max()

            rolling_range = rolling_max - rolling_min

            #######################################################################
            # Rolling Mean
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Mean{window}",
                values=rolling_mean,
            )

            #######################################################################
            # Rolling Standard Deviation
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Std{window}",
                values=rolling_std,
            )

            #######################################################################
            # Rolling Range
            #######################################################################

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Range{window}",
                values=rolling_range,
            )

            #######################################################################
            # Rolling Z-Score
            #######################################################################

            zscore = (indicator - rolling_mean) / (rolling_std + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_ZScore{window}",
                values=zscore,
            )

            #######################################################################
            # Percentile
            #######################################################################

            percentile = utils.rolling_percentile(
                indicator,
                window,
            )

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Percentile{window}",
                values=percentile,
                valid_range=(0, 1),
            )

            #######################################################################
            # Position inside rolling range
            #######################################################################

            position = (indicator - rolling_min) / (rolling_range + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Position{window}",
                values=position,
                valid_range=(0, 1),
            )

            #######################################################################
            # Distance from rolling mean
            #######################################################################

            distance_mean = indicator - rolling_mean

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceMean{window}",
                values=distance_mean,
            )

            #######################################################################
            # Normalized distance from rolling mean
            #######################################################################

            distance_mean_norm = distance_mean / (rolling_mean.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_DistanceMean{window}_Norm",
                values=distance_mean_norm,
            )

            #######################################################################
            # Relative variability
            #######################################################################

            variability = rolling_std / (rolling_mean.abs() + EPS)

            self._add_feature(
                df=df,
                name=name,
                postfix=f"{base_postfix}_Variability{window}",
                values=variability,
            )

    ###############################################################################
    # Iteration 4
    # Oscillator Intelligence
    ###############################################################################

    def _oscillator_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Generate high-level oscillator state and event features.

        Uses:
            RSI(5)
            RSI(7)
            STOCH_K(14)
            STOCH_D(14)

        All required base indicators are retrieved through BaseFeatureGenerator.
        """

        config = self._config

        ###########################################################################
        # Retrieve Base Indicators
        ###########################################################################

        rsi5 = self.get_feature(
            df=df,
            name="RSI",
            postfix="5",
        )

        rsi7 = self.get_feature(
            df=df,
            name="RSI",
            postfix="7",
        )

        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
        )

        stoch_d = self.get_feature(
            df=df,
            name="STOCH_D",
        )

        ###########################################################################
        # RSI
        ###########################################################################

        for length in config.rsi_lengths:

            rsi = self.get_feature(
                df=df,
                name="RSI",
                postfix=str(length),
            )
            
            self._add_feature(
                df=df,
                name=f"RSI{length}_Overbought",
                values=(rsi >= config.rsi_overbought),
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_Oversold",
                values=(rsi <= config.rsi_oversold),
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_BullZone",
                values=(rsi > config.oscillator_baseline),
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_Extreme",
                values=(
                    (rsi >= config.rsi_extreme_high) | (rsi <= config.rsi_extreme_low)
                ),
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

            ###########################################################################
            # RSI Cross Events
            ###########################################################################

            rsi_cross_up_50 = (rsi > config.oscillator_baseline) & (
                rsi.shift(1) <= config.oscillator_baseline
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_CrossUp50",
                values=rsi_cross_up_50,
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

            rsi_cross_down_50 = (rsi < config.oscillator_baseline) & (
                rsi.shift(1) >= config.oscillator_baseline
            )

            self._add_feature(
                df=df,
                name=f"RSI{length}_CrossDown50",
                values=rsi_cross_down_50,
                dtype=config.int_dtype,
                valid_range=(0, 1),
            )

        ###########################################################################
        # RSI Relative Structure
        ###########################################################################

        rsi_spread = rsi5 - rsi7

        self._add_feature(
            df=df,
            name="RSI5_7_Spread",
            values=rsi_spread,
        )

        self._add_feature(
            df=df,
            name="RSI5_Above_RSI7",
            values=(rsi5 > rsi7),
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic State
        ###########################################################################

        self._add_feature(
            df=df,
            name="STOCH_Overbought",
            values=(stoch_k >= config.stochastic_overbought),
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        self._add_feature(
            df=df,
            name="STOCH_Oversold",
            values=(stoch_k <= config.stochastic_oversold),
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic Crossovers
        ###########################################################################

        bull_cross = (stoch_k > stoch_d) & (stoch_k.shift(1) <= stoch_d.shift(1))

        self._add_feature(
            df=df,
            name="STOCH_BullCross",
            values=bull_cross,
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        bear_cross = (stoch_k < stoch_d) & (stoch_k.shift(1) >= stoch_d.shift(1))

        self._add_feature(
            df=df,
            name="STOCH_BearCross",
            values=bear_cross,
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Stochastic Relationship
        ###########################################################################

        self._add_feature(
            df=df,
            name="STOCH_KAboveD",
            values=(stoch_k > stoch_d),
            dtype=config.int_dtype,
            valid_range=(0, 1),
        )

        stoch_spread = stoch_k - stoch_d

        self._add_feature(
            df=df,
            name="STOCH_Spread",
            values=stoch_spread,
        )

        ###########################################################################
        # Oscillator Agreement
        ###########################################################################

        bullish_votes = (
            (rsi5 > config.oscillator_baseline).astype(np.float32)
            + (rsi7 > config.oscillator_baseline).astype(np.float32)
            + (stoch_k > config.oscillator_baseline).astype(np.float32)
            + (stoch_k > stoch_d).astype(np.float32)
        )

        oscillator_bullish_agreement = bullish_votes / 4.0

        self._add_feature(
            df=df,
            name="OscillatorBullishAgreement",
            values=oscillator_bullish_agreement,
            normalized=True,
            valid_range=(0, 1),
        )

        ###########################################################################
        # Oscillator Extreme Agreement
        ###########################################################################

        extreme_votes = (
            ((rsi5 >= config.rsi_overbought) | (rsi5 <= config.rsi_oversold)).astype(
                np.float32
            )
            + ((rsi7 >= config.rsi_overbought) | (rsi7 <= config.rsi_oversold)).astype(
                np.float32
            )
            + (
                (stoch_k >= config.stochastic_overbought)
                | (stoch_k <= config.stochastic_oversold)
            ).astype(np.float32)
        )

        oscillator_extreme_agreement = extreme_votes / 3.0

        self._add_feature(
            df=df,
            name="OscillatorExtremeAgreement",
            values=oscillator_extreme_agreement,
            normalized=True,
            valid_range=(0, 1),
        )

        return df

    ###############################################################################
    # Iteration 5
    # Momentum Divergence
    ###############################################################################

    def _momentum_divergence(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate quantitative price-momentum divergence features.

        The divergence engine compares the recent normalized trend of price with
        the recent normalized trend of momentum oscillators.

        Positive divergence
        -------------------
        Oscillator trend is stronger than the price trend.

        Negative divergence
        -------------------
        Oscillator trend is weaker than the price trend.

        Features
        --------
        RSI5PriceDivergence
        RSI7PriceDivergence
        ROC3PriceDivergence
        ROC5PriceDivergence
        MOM5PriceDivergence
        MOM10PriceDivergence
        STOCHKPriceDivergence
        STOCHDPriceDivergence

        BullishDivergenceStrength
        BearishDivergenceStrength

        BullishDivergenceAgreement
        BearishDivergenceAgreement

        DivergenceConsensus
        DivergenceMagnitude
        DivergencePersistence
        """

        config = self._config

        divergence_window = config.divergence_window

        normalization_window = config.divergence_normalization_window

        ###########################################################################
        # Retrieve base indicators
        ###########################################################################

        rsi5 = self.get_feature(
            df=df,
            name="RSI",
            postfix="5",
        ).astype("float64")

        rsi7 = self.get_feature(
            df=df,
            name="RSI",
            postfix="7",
        ).astype("float64")

        roc3 = self.get_feature(
            df=df,
            name="ROC",
            postfix="3",
        ).astype("float64")

        roc5 = self.get_feature(
            df=df,
            name="ROC",
            postfix="5",
        ).astype("float64")

        mom5 = self.get_feature(
            df=df,
            name="MOM",
            postfix="5",
        ).astype("float64")

        mom10 = self.get_feature(
            df=df,
            name="MOM",
            postfix="10",
        ).astype("float64")

        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
        ).astype("float64")

        stoch_d = self.get_feature(
            df=df,
            name="STOCH_D",
        ).astype("float64")

        close = cache.close

        ###########################################################################
        # Price Trend
        #
        # Log prices are used because their slope is approximately scale
        # independent across stocks with very different nominal prices.
        ###########################################################################

        log_close = pd.Series(np.log(close))

        price_slope = utils.rolling_slope(
            log_close,
            divergence_window,
        )

        price_slope_normalized = utils.normalize_trend_series(
            price_slope,
            normalization_window,
        )

        ###########################################################################
        # Oscillator Divergence Helper
        ###########################################################################

        divergence_series: dict[str, pd.Series] = {}

        indicator_map = {
            "RSI5": rsi5,
            "RSI7": rsi7,
            "ROC3": roc3,
            "ROC5": roc5,
            "MOM5": mom5,
            "MOM10": mom10,
            "STOCHK": stoch_k,
            "STOCHD": stoch_d,
        }

        for indicator_name, indicator in indicator_map.items():
            oscillator_slope = utils.rolling_slope(
                indicator,
                divergence_window,
            )

            oscillator_slope_normalized = utils.normalize_trend_series(
                oscillator_slope,
                normalization_window,
            )

            divergence = oscillator_slope_normalized - price_slope_normalized

            # Compress extreme values while retaining direction.
            divergence = np.tanh(divergence)

            divergence = pd.Series(
                divergence,
                index=df.index,
            )

            divergence_series[indicator_name] = divergence

            self._add_feature(
                df=df,
                name=f"{indicator_name}PriceDivergence",
                values=divergence,
                valid_range=(-1.0, 1.0),
            )

        ###########################################################################
        # Divergence Matrix
        ###########################################################################

        divergence_frame = pd.DataFrame(
            divergence_series,
            index=df.index,
        )

        ###########################################################################
        # Bullish Divergence Strength
        #
        # Positive oscillator-price divergences indicate strengthening momentum
        # relative to price.
        ###########################################################################

        bullish_strength = divergence_frame.clip(lower=0.0).mean(axis=1)

        self._add_feature(
            df=df,
            name="BullishDivergenceStrength",
            values=bullish_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Strength
        #
        # Magnitude of negative oscillator-price divergence.
        ###########################################################################

        bearish_strength = -divergence_frame.clip(upper=0.0).mean(axis=1)

        self._add_feature(
            df=df,
            name="BearishDivergenceStrength",
            values=bearish_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bullish Divergence Agreement
        #
        # Fraction of momentum indicators showing positive divergence.
        ###########################################################################

        bullish_agreement = divergence_frame.gt(0.0).mean(axis=1)

        self._add_feature(
            df=df,
            name="BullishDivergenceAgreement",
            values=bullish_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Agreement
        ###########################################################################

        bearish_agreement = divergence_frame.lt(0.0).mean(axis=1)

        self._add_feature(
            df=df,
            name="BearishDivergenceAgreement",
            values=bearish_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Divergence Consensus
        #
        # Range:
        #     -1 -> unanimously bearish divergence
        #      0 -> mixed / no divergence
        #     +1 -> unanimously bullish divergence
        ###########################################################################

        divergence_consensus = bullish_agreement - bearish_agreement

        self._add_feature(
            df=df,
            name="DivergenceConsensus",
            values=divergence_consensus,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # Divergence Magnitude
        #
        # Measures how different momentum behavior is from price behavior,
        # regardless of direction.
        ###########################################################################

        divergence_magnitude = divergence_frame.abs().mean(axis=1)

        self._add_feature(
            df=df,
            name="DivergenceMagnitude",
            values=divergence_magnitude,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Signed Divergence Score
        #
        # Combines direction, agreement, and strength.
        ###########################################################################

        signed_divergence_score = (
            bullish_strength * bullish_agreement - bearish_strength * bearish_agreement
        )

        signed_divergence_score = signed_divergence_score.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="DivergenceScore",
            values=signed_divergence_score,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # Divergence Persistence
        #
        # Measures whether the signed divergence has remained directionally
        # consistent during the recent divergence window.
        ###########################################################################

        divergence_direction = pd.Series(np.sign(signed_divergence_score))

        same_direction = (divergence_direction == divergence_direction.shift(1)).astype(
            "float64"
        )

        # Zero-divergence observations should not count as persistence.
        same_direction = same_direction.where(
            divergence_direction != 0,
            0.0,
        )

        divergence_persistence = same_direction.rolling(
            window=divergence_window,
            min_periods=divergence_window,
        ).mean()

        self._add_feature(
            df=df,
            name="DivergencePersistence",
            values=divergence_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bullish Divergence Setup
        #
        # Stronger when:
        #   price trend is weak / negative
        #   while momentum divergence is positive.
        ###########################################################################

        price_down_pressure = (-price_slope_normalized).clip(
            lower=0.0,
        )

        price_down_pressure = np.tanh(price_down_pressure)

        bullish_setup = bullish_strength * bullish_agreement * price_down_pressure

        bullish_setup = pd.Series(
            bullish_setup,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BullishDivergenceSetup",
            values=bullish_setup,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Bearish Divergence Setup
        #
        # Stronger when:
        #   price trend remains positive
        #   while momentum begins weakening.
        ###########################################################################

        price_up_pressure = price_slope_normalized.clip(
            lower=0.0,
        )

        price_up_pressure = np.tanh(price_up_pressure)

        bearish_setup = bearish_strength * bearish_agreement * price_up_pressure

        bearish_setup = pd.Series(
            bearish_setup,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BearishDivergenceSetup",
            values=bearish_setup,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Momentum Regime
    ###############################################################################

    def _momentum_regime(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level momentum regime features.

        Regime dimensions
        -----------------
        MomentumDirection
            Signed market momentum in [-1, 1].

        MomentumStrength
            Absolute momentum strength in [0, 1].

        MomentumAgreement
            Degree of agreement between indicators in [0, 1].

        MomentumPersistence
            Degree to which bullish/bearish momentum has persisted.

        MomentumStability
            Smoothness of the momentum state in [0, 1].

        MomentumAcceleration
            Whether the aggregate momentum regime is strengthening or weakening.

        MomentumExpansion
            Whether momentum dispersion is currently expanding.

        MomentumCompression
            Whether momentum dispersion is contracting.

        BullishMomentumRegime
            Continuous confidence of a bullish momentum regime.

        BearishMomentumRegime
            Continuous confidence of a bearish momentum regime.

        NeutralMomentumRegime
            Continuous confidence of a neutral / conflicting regime.

        MomentumRegimeScore
            Final signed regime score in [-1, 1].
        """

        config = self._config

        regime_window = config.regime_window

        ###########################################################################
        # Retrieve base momentum indicators
        ###########################################################################

        rsi5 = self.get_feature(
            df=df,
            name="RSI",
            postfix="5",
        ).astype("float64")

        rsi7 = self.get_feature(
            df=df,
            name="RSI",
            postfix="7",
        ).astype("float64")

        roc3 = self.get_feature(
            df=df,
            name="ROC",
            postfix="3",
        ).astype("float64")

        roc5 = self.get_feature(
            df=df,
            name="ROC",
            postfix="5",
        ).astype("float64")

        mom5 = self.get_feature(
            df=df,
            name="MOM",
            postfix="5",
        ).astype("float64")

        mom10 = self.get_feature(
            df=df,
            name="MOM",
            postfix="10",
        ).astype("float64")

        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
        ).astype("float64")

        stoch_d = self.get_feature(
            df=df,
            name="STOCH_D",
        ).astype("float64")

        ###########################################################################
        # Retrieve divergence information from Iteration 5
        ###########################################################################

        divergence_score = self.get_feature(
            df=df,
            name="DivergenceScore",
        ).astype("float64")

        bullish_divergence = self.get_feature(
            df=df,
            name="BullishDivergenceStrength",
        ).astype("float64")

        bearish_divergence = self.get_feature(
            df=df,
            name="BearishDivergenceStrength",
        ).astype("float64")

        ###########################################################################
        # 1. Normalize each indicator into approximately [-1, 1]
        ###########################################################################

        rsi5_norm = utils.center_oscillator(
            rsi5,
            midpoint=50.0,
            half_range=50.0,
        )

        rsi7_norm = utils.center_oscillator(
            rsi7,
            midpoint=50.0,
            half_range=50.0,
        )

        stoch_k_norm = utils.center_oscillator(
            stoch_k,
            midpoint=50.0,
            half_range=50.0,
        )

        stoch_d_norm = utils.center_oscillator(
            stoch_d,
            midpoint=50.0,
            half_range=50.0,
        )

        # ROC is already percentage-like, but potentially unbounded.
        roc3_norm = utils.signed_tanh(
            roc3,
            scale=5.0,
        )

        roc5_norm = utils.signed_tanh(
            roc5,
            scale=7.5,
        )

        # MOM is nominal-price dependent, so normalize by its own recent magnitude
        # rather than comparing raw values directly across stocks.
        mom5_scale = (
            mom5.abs()
            .rolling(
                regime_window,
                min_periods=regime_window,
            )
            .mean()
        )

        mom10_scale = (
            mom10.abs()
            .rolling(
                regime_window,
                min_periods=regime_window,
            )
            .mean()
        )

        mom5_norm = np.tanh(mom5 / (mom5_scale + EPS))

        mom10_norm = np.tanh(mom10 / (mom10_scale + EPS))

        mom5_norm = pd.Series(
            mom5_norm,
            index=df.index,
        )

        mom10_norm = pd.Series(
            mom10_norm,
            index=df.index,
        )

        ###########################################################################
        # Build normalized momentum matrix
        ###########################################################################

        normalized = pd.DataFrame(
            {
                "RSI5": rsi5_norm,
                "RSI7": rsi7_norm,
                "ROC3": roc3_norm,
                "ROC5": roc5_norm,
                "MOM5": mom5_norm,
                "MOM10": mom10_norm,
                "STOCHK": stoch_k_norm,
                "STOCHD": stoch_d_norm,
            },
            index=df.index,
        )

        ###########################################################################
        # 2. Momentum Direction
        #
        # -1 = strongly bearish
        #  0 = mixed / neutral
        # +1 = strongly bullish
        ###########################################################################

        momentum_direction = normalized.mean(axis=1).clip(-1.0, 1.0)

        self._add_feature(
            df=df,
            name="MomentumDirection",
            values=momentum_direction,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 3. Momentum Strength
        #
        # Absolute magnitude of normalized momentum.
        ###########################################################################

        momentum_strength = normalized.abs().mean(axis=1).clip(0.0, 1.0)

        self._add_feature(
            df=df,
            name="MomentumStrength",
            values=momentum_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 4. Momentum Agreement
        #
        # High when most indicators agree on bullish/bearish direction.
        ###########################################################################

        directions = pd.DataFrame(np.sign(normalized))

        bullish_fraction = directions.gt(0).mean(axis=1)

        bearish_fraction = directions.lt(0).mean(axis=1)

        momentum_agreement = np.maximum(
            bullish_fraction,
            bearish_fraction,
        )

        self._add_feature(
            df=df,
            name="MomentumAgreement",
            values=momentum_agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Momentum Conflict
        #
        # Near 1 when bullish and bearish votes are balanced.
        ###########################################################################

        momentum_conflict = (1.0 - np.abs(bullish_fraction - bearish_fraction)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumConflict",
            values=momentum_conflict,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Momentum Persistence
        #
        # Measures how consistently the aggregate momentum direction has remained
        # unchanged over the recent regime window.
        ###########################################################################

        aggregate_direction = pd.Series(np.sign(momentum_direction))

        same_direction = (aggregate_direction == aggregate_direction.shift(1)).astype(
            "float64"
        )

        same_direction = same_direction.where(
            aggregate_direction != 0,
            0.0,
        )

        momentum_persistence = same_direction.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).mean()

        self._add_feature(
            df=df,
            name="MomentumPersistence",
            values=momentum_persistence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 7. Momentum Stability
        #
        # Smooth directional momentum receives high stability.
        ###########################################################################

        direction_volatility = momentum_direction.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).std()

        momentum_stability = (1.0 / (1.0 + direction_volatility)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumStability",
            values=momentum_stability,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 8. Momentum Acceleration
        #
        # Positive = aggregate momentum strengthening.
        # Negative = aggregate momentum deteriorating.
        ###########################################################################

        momentum_acceleration = momentum_direction.diff()

        momentum_acceleration = np.tanh(momentum_acceleration)

        momentum_acceleration = pd.Series(
            momentum_acceleration,
            index=df.index,
        )

        self._add_feature(
            df=df,
            name="MomentumAcceleration",
            values=momentum_acceleration,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 9. Momentum Dispersion
        #
        # Cross-indicator disagreement in magnitude.
        ###########################################################################

        momentum_dispersion = normalized.std(
            axis=1,
        )

        # Maximum theoretical dispersion is limited for variables in [-1,1].
        momentum_dispersion = (momentum_dispersion / 1.0).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumDispersion",
            values=momentum_dispersion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 10. Momentum Expansion
        ###########################################################################

        dispersion_mean = momentum_dispersion.rolling(
            window=regime_window,
            min_periods=regime_window,
        ).mean()

        momentum_expansion = momentum_dispersion / (dispersion_mean + EPS)

        momentum_expansion = np.tanh(momentum_expansion)

        momentum_expansion = pd.Series(
            momentum_expansion,
            index=df.index,
        ).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumExpansion",
            values=momentum_expansion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 11. Momentum Compression
        ###########################################################################

        momentum_compression = pd.Series((1.0 - momentum_expansion)).clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumCompression",
            values=momentum_compression,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 12. Bullish Regime Confidence
        ###########################################################################

        bullish_direction = momentum_direction.clip(lower=0.0)

        bullish_regime = bullish_direction * momentum_strength * momentum_agreement

        # Give bullish divergence a modest confirmation role.
        bullish_regime = 0.85 * bullish_regime + 0.15 * bullish_divergence

        bullish_regime = bullish_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BullishMomentumRegime",
            values=bullish_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 13. Bearish Regime Confidence
        ###########################################################################

        bearish_direction = (-momentum_direction).clip(
            lower=0.0,
        )

        bearish_regime = bearish_direction * momentum_strength * momentum_agreement

        bearish_regime = 0.85 * bearish_regime + 0.15 * bearish_divergence

        bearish_regime = bearish_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="BearishMomentumRegime",
            values=bearish_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 14. Neutral / Conflicted Regime
        ###########################################################################

        neutral_regime = momentum_conflict * (1.0 - momentum_strength)

        neutral_regime = neutral_regime.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="NeutralMomentumRegime",
            values=neutral_regime,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 15. Momentum Regime Quality
        #
        # High when momentum is:
        #     strong
        #     agreed upon
        #     persistent
        #     stable
        ###########################################################################

        momentum_quality = (
            momentum_strength
            * momentum_agreement
            * momentum_persistence
            * momentum_stability
        )

        momentum_quality = momentum_quality.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumRegimeQuality",
            values=momentum_quality,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 16. Final Signed Momentum Regime Score
        #
        # -1 = strong bearish regime
        #  0 = neutral/conflicted
        # +1 = strong bullish regime
        ###########################################################################

        momentum_regime_score = bullish_regime - bearish_regime

        # Allow divergence to influence the final regime slightly.
        momentum_regime_score = 0.90 * momentum_regime_score + 0.10 * divergence_score

        momentum_regime_score = momentum_regime_score.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumRegimeScore",
            values=momentum_regime_score,
            valid_range=(-1.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 7
    # Momentum Intelligence
    ###############################################################################

    def _momentum_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level momentum intelligence features.

        These features summarize the outputs of Iterations 2-6.

        Generated features
        ------------------
        MomentumConfidence
            Confidence in the current directional momentum state.

        MomentumQuality
            Strength adjusted for agreement, persistence, and stability.

        MomentumExhaustion
            Degree to which momentum appears overextended or vulnerable
            to reversal.

        MomentumTiming
            Measures whether momentum is favorable and not yet excessively
            exhausted.

        MomentumCompositeScore
            Final signed momentum intelligence score in [-1, 1].

        Notes
        -----
        All generated features are derived from backward-looking features only.
        """

        ###########################################################################
        # Retrieve regime features
        ###########################################################################

        momentum_direction = self.get_feature(
            df=df,
            name="MomentumDirection",
        ).astype("float64")

        momentum_strength = self.get_feature(
            df=df,
            name="MomentumStrength",
        ).astype("float64")

        momentum_agreement = self.get_feature(
            df=df,
            name="MomentumAgreement",
        ).astype("float64")

        momentum_persistence = self.get_feature(
            df=df,
            name="MomentumPersistence",
        ).astype("float64")

        momentum_stability = self.get_feature(
            df=df,
            name="MomentumStability",
        ).astype("float64")

        momentum_acceleration = self.get_feature(
            df=df,
            name="MomentumAcceleration",
        ).astype("float64")

        regime_quality = self.get_feature(
            df=df,
            name="MomentumRegimeQuality",
        ).astype("float64")

        ###########################################################################
        # Retrieve divergence features
        ###########################################################################

        divergence_score = self.get_feature(
            df=df,
            name="DivergenceScore",
        ).astype("float64")

        bullish_divergence_setup = self.get_feature(
            df=df,
            name="BullishDivergenceSetup",
        ).astype("float64")

        bearish_divergence_setup = self.get_feature(
            df=df,
            name="BearishDivergenceSetup",
        ).astype("float64")

        divergence_persistence = self.get_feature(
            df=df,
            name="DivergencePersistence",
        ).astype("float64")

        ###########################################################################
        # Retrieve oscillator intelligence
        ###########################################################################

        oscillator_agreement = self.get_feature(
            df=df,
            name="OscillatorBullishAgreement",
        ).astype("float64")

        oscillator_extreme = self.get_feature(
            df=df,
            name="OscillatorExtremeAgreement",
        ).astype("float64")

        ###########################################################################
        # Retrieve base oscillators
        ###########################################################################

        rsi5 = self.get_feature(
            df=df,
            name="RSI",
            postfix="5",
        ).astype("float64")

        rsi7 = self.get_feature(
            df=df,
            name="RSI",
            postfix="7",
        ).astype("float64")

        stoch_k = self.get_feature(
            df=df,
            name="STOCH_K",
        ).astype("float64")

        ###########################################################################
        # 1. Momentum Confidence
        #
        # High when:
        #   - momentum is strong
        #   - indicators agree
        #   - direction persists
        #   - regime is structurally good
        ###########################################################################

        momentum_confidence = (
            0.30 * momentum_strength
            +
            0.25 * momentum_agreement
            +
            0.20 * momentum_persistence
            +
            0.15 * momentum_stability
            +
            0.10 * regime_quality
        )

        momentum_confidence = (
            momentum_confidence
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        self._add_feature(
            df=df,
            name="MomentumConfidence",
            values=momentum_confidence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Momentum Quality
        #
        # Multiplicative formulation penalizes weak links:
        #
        # strong momentum + poor agreement
        # should not receive high quality.
        ###########################################################################

        momentum_quality = (
            momentum_strength
            *
            momentum_agreement
            *
            momentum_persistence
            *
            momentum_stability
        )

        # Fourth-root keeps the score interpretable instead of becoming
        # excessively small after multiplication.
        momentum_quality = (
            momentum_quality
            .clip(lower=0.0)
            ** 0.25
        )

        momentum_quality = momentum_quality.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumQuality",
            values=momentum_quality,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 3. Momentum Exhaustion
        #
        # Exhaustion is stronger when:
        #   - RSI is highly stretched
        #   - Stochastic is highly stretched
        #   - oscillators broadly agree that conditions are extreme
        #   - divergence exists against current momentum direction
        ###########################################################################

        rsi5_extreme = (
            (
                rsi5 - 50.0
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        rsi7_extreme = (
            (
                rsi7 - 50.0
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        stoch_extreme = (
            (
                stoch_k - 50.0
            ).abs()
            / 50.0
        ).clip(
            0.0,
            1.0,
        )

        oscillator_stretch = (
            rsi5_extreme
            +
            rsi7_extreme
            +
            stoch_extreme
        ) / 3.0

        ###########################################################################
        # Direction-specific adverse divergence
        ###########################################################################

        bullish_direction = (
            momentum_direction
            .clip(lower=0.0)
        )

        bearish_direction = (
            -momentum_direction
        ).clip(lower=0.0)

        adverse_divergence = (
            bullish_direction
            * bearish_divergence_setup
            +
            bearish_direction
            * bullish_divergence_setup
        )

        exhaustion = (
            0.40 * oscillator_stretch
            +
            0.25 * oscillator_extreme
            +
            0.25 * adverse_divergence
            +
            0.10 * divergence_persistence
        )

        exhaustion = exhaustion.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumExhaustion",
            values=exhaustion,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 4. Momentum Timing
        #
        # Good timing requires:
        #   high confidence
        #   high quality
        #   low exhaustion
        #   favorable acceleration
        ###########################################################################

        acceleration_support = (
            0.5
            +
            0.5 * momentum_acceleration
        ).clip(
            0.0,
            1.0,
        )

        timing = (
            momentum_confidence
            *
            momentum_quality
            *
            (
                1.0
                -
                exhaustion
            )
        )

        # Blend in acceleration rather than multiplying fully,
        # otherwise one noisy acceleration observation may destroy the score.
        timing = (
            0.80 * timing
            +
            0.20 * acceleration_support
        )

        timing = timing.clip(
            0.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumTiming",
            values=timing,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Momentum Composite Score
        #
        # Final signed score:
        #
        #   -1 -> high-quality bearish momentum
        #    0 -> neutral / conflicted
        #   +1 -> high-quality bullish momentum
        #
        # Direction remains explicit; quality and timing scale its magnitude.
        ###########################################################################

        directional_core = (
            momentum_direction
            *
            (
                0.40 * momentum_confidence
                +
                0.35 * momentum_quality
                +
                0.25 * timing
            )
        )

        ###########################################################################
        # Divergence adjustment
        ###########################################################################

        divergence_adjustment = (
            0.10
            *
            divergence_score
        )

        ###########################################################################
        # Oscillator agreement adjustment
        #
        # Convert [0,1] bullish agreement to [-1,1].
        ###########################################################################

        oscillator_direction = (
            2.0 * oscillator_agreement
            -
            1.0
        )

        oscillator_adjustment = (
            0.05
            *
            oscillator_direction
        )

        ###########################################################################
        # Exhaustion penalty
        #
        # Preserve direction but reduce confidence when stretched.
        ###########################################################################

        exhaustion_penalty = (
            1.0
            -
            0.50 * exhaustion
        )

        composite = (
            directional_core
            *
            exhaustion_penalty
            +
            divergence_adjustment
            +
            oscillator_adjustment
        )

        composite = composite.clip(
            -1.0,
            1.0,
        )

        self._add_feature(
            df=df,
            name="MomentumCompositeScore",
            values=composite,
            valid_range=(-1.0, 1.0),
        )

        return df
