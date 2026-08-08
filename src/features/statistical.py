from __future__ import annotations

from dataclasses import dataclass, field

from typing import Literal, Optional

import numpy as np
import pandas as pd

from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)
from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
    validate_windows,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-10

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class StatisticalConfig:
    """
    Configuration for statistical feature generator.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    statistical_windows: tuple[int, ...] = (10, 20)

    def __post_init__(self) -> None:
        
        validate_common_config(self)
        
        for name in ("statistical_windows",):
            object.__setattr__(self, name, validate_windows(name, getattr(self, name)))

###############################################################################
# Cache
###############################################################################


@dataclass(slots=True)
class StatisticalCache:
    """
    Frequently reused series in StatisticalFeatures.
    """
    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################


class StatisticalFeatures(BaseFeatureGenerator):
    """
    Production-quality statistical feature generator.

    This class computes multiple groups of statistical features, including:

    - Distribution: Describe return distribution (MeanReturn, MedianReturn, StdReturn, Variance, Skewness, Kurtosis)
    - Efficiency: Trend vs noise (IQR, MAD)
    - Entropy: Market randomness (Coefficient of Variation)
    - Persistence: Trend persistence (EfficiencyRatio, NoiseRatio)
    - Fractal: Market complexity
    - Robust Statistics: Outlier-resistant statistics
    - Regime Detection: Detect trending vs ranging markets
    """

    ###########################################################################
    # Constructor
    ###########################################################################

    def __init__(
        self,
        config: StatisticalConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, StatisticalConfig)
        
        metadata = FeatureMetadata(
            name="StatisticalFeatures",
            category="statistical",
            version="1.0.0",
            description="Statistical feature generator.",
            feature_prefix="Stat",
            tags=[
                "statistical",
            ],
        )

        super().__init__(
            metadata=metadata, 
            configuration=self._config
        )

    ####################################################################
    # public API
    ####################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:

        if not self.enabled:
            return df

        # self._validate(df)
        
        # cache = self._build_cache(df)

        #######################################################################
        # Feature generation
        #######################################################################

        self._statistical_features(df)

        # if self._config.fillna:
        #     data = self._fill_missing(data)

        return df

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> StatisticalCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return StatisticalCache(
            open=open,
            high=high,
            low=low,
            close=close,
        )

    ####################################################################
    # Utility Functions
    ####################################################################

    ####################################################################
    # Statistical Feature Generators
    ####################################################################

    def _statistical_features(
        self,
        df: pd.DataFrame,
    ) -> None:
        close = df[CLOSE]

        returns = close.pct_change()

        log_returns = pd.Series(np.log(close / close.shift(1)))

        for window in self._config.statistical_windows:

            ############################################################
            # Distribution Statistics
            ############################################################

            return_rolling = returns.rolling(window)

            self.add_feature(
                df=df,
                name="MeanReturn",
                values=return_rolling.mean(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="MedianReturn",
                values=return_rolling.median(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="StdReturn",
                values=return_rolling.std(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Variance",
                values=return_rolling.var(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Skewness",
                values=return_rolling.skew(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Kurtosis",
                values=return_rolling.kurt(),
                postfix=str(window),
            )

            ############################################################
            # Robust Statistics
            ############################################################

            q25 = return_rolling.quantile(0.25)
            q75 = return_rolling.quantile(0.75)

            self.add_feature(
                df=df,
                name="IQR",
                values=q75 - q25,
                postfix=str(window),
            )

            mad = return_rolling.apply(
                lambda x: np.median(np.abs(x - np.median(x))),
                raw=True,
            )

            self.add_feature(
                df=df,
                name="MAD",
                values=mad,
                postfix=str(window),
            )

            ############################################################
            # Coefficient of Variation
            ############################################################

            rolling_close = close.rolling(window)

            mean_price = rolling_close.mean()

            std_price = rolling_close.std()

            self.add_feature(
                df=df,
                name="CoeffVariation",
                values=std_price / (mean_price + EPS),
                postfix=str(window),
            )

            ############################################################
            # Trend Efficiency (Kaufman ER)
            ############################################################

            change = (close - close.shift(window)).abs()

            volatility = close.diff().abs().rolling(window).sum()

            efficiency_ratio = change / (volatility + EPS),

            self.add_feature(
                df=df,
                name="EfficiencyRatio",
                values=efficiency_ratio,
                postfix=str(window),
            )

            ############################################################
            # Noise Ratio
            ############################################################

            self.add_feature(
                df=df,
                name="NoiseRatio",
                values=1.0 - efficiency_ratio,
                postfix=str(window),
            )

            ############################################################
            # Entropy
            ############################################################

            entropy = return_rolling.apply(
                lambda x: -np.sum(
                    p * np.log2(p)
                    for p in np.histogram(x, bins=10)[0] / len(x)
                    if p > 0
                ),
                raw=False,
            )

            self.add_feature(
                df=df,
                name="Entropy",
                values=entropy,
                postfix=str(window),
            )

            ############################################################
            # Positive Return Ratio
            ############################################################

            self.add_feature(
                df=df,
                name="PositiveRatio",
                values=return_rolling.apply(lambda x: np.mean(x > 0), raw=True),
                postfix=str(window),
            )

            ############################################################
            # Negative Return Ratio
            ############################################################

            self.add_feature(
                df=df,
                name="NegativeRatio",
                values=return_rolling.apply(lambda x: np.mean(x < 0), raw=True),
                postfix=str(window),
            )

            ############################################################
            # Trend Persistence
            ############################################################

            signs = np.sign(returns)

            persistence = signs == signs.shift(1)

            self.add_feature(
                df=df,
                name="Persistence",
                values=persistence.rolling(window).mean(),
                postfix=str(window),
            )

            ############################################################
            # Directional Balance
            ############################################################

            pos_sum = returns.clip(lower=0).rolling(window).sum()

            neg_sum = (-returns.clip(upper=0)).rolling(window).sum()

            self.add_feature(
                df=df,
                name="DirectionalBalance",
                values=pos_sum / (neg_sum + EPS),
                postfix=str(window),
            )

            ############################################################
            # Hurst Proxy
            ############################################################

            rolling_std_returns = returns.rolling(window).std()

            rolling_std_price = close.rolling(window).std()

            self.add_feature(
                df=df,
                name="HurstProxy",
                values=rolling_std_price / (rolling_std_returns + EPS),
                postfix=str(window),
            )

            ############################################################
            # Tail Risk
            ############################################################

            self.add_feature(
                df=df,
                name="VaR95",
                values=return_rolling.quantile(0.05),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="CVaR95",
                values=return_rolling.apply(
                        lambda x: (
                            x[x <= np.quantile(x, 0.05)].mean()
                            if np.any(x <= np.quantile(x, 0.05))
                            else np.nan
                        ),
                        raw=False,
                    ),
                postfix=str(window),
            )

            ############################################################
            # Outlier Frequency
            ############################################################

            rolling_mean = return_rolling.mean()
            rolling_std = return_rolling.std()

            z = (returns - rolling_mean) / (rolling_std + EPS)

            self.add_feature(
                df=df,
                name="OutlierFrequency",
                values=(z.abs() > 2).rolling(window).mean(),
                postfix=str(window),
            )

            ############################################################
            # Regime Detection
            ############################################################

            self.add_feature(
                df=df,
                name="TrendingRegime",
                values=(efficiency_ratio > 0.6).astype(np.int8),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="RangingRegime",
                values=(efficiency_ratio < 0.3).astype(np.int8),
                postfix=str(window),
            )

            ############################################################
            # Log Return Statistics
            ############################################################

            log_roll = log_returns.rolling(window)

            self.add_feature(
                df=df,
                name="LogMean",
                values=log_roll.mean(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LogStd",
                values=log_roll.std(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LogSkew",
                values=log_roll.skew(),
                postfix=str(window),
            )

            ############################################################
            # Maximum Excursion
            ############################################################

            self.add_feature(
                df=df,
                name="MaxGain",
                values=return_rolling.max(),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="MaxLoss",
                values=return_rolling.min(),
                postfix=str(window),
            )