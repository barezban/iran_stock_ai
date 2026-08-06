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

        log_returns = np.log(close / close.shift(1))
        log_returns = pd.Series(log_returns, index=close.index)

        for window in self._config.statistical_windows:

            ############################################################
            # Distribution Statistics
            ############################################################

            rolling = returns.rolling(window)

            self.add_feature(
                df=df,
                name="MeanReturn",
                values=pd.Series(rolling.mean(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="MedianReturn",
                values=pd.Series(rolling.median(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="StdReturn",
                values=pd.Series(rolling.std(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Variance",
                values=pd.Series(rolling.var(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Skewness",
                values=pd.Series(rolling.skew(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="Kurtosis",
                values=pd.Series(rolling.kurt(), index=df.index),
                postfix=str(window),
            )

            ############################################################
            # Robust Statistics
            ############################################################

            q25 = rolling.quantile(0.25)
            q75 = rolling.quantile(0.75)

            self.add_feature(
                df=df,
                name="IQR",
                values=pd.Series(q75 - q25, index=df.index),
                postfix=str(window),
            )

            mad = rolling.apply(
                lambda x: np.median(np.abs(x - np.median(x))),
                raw=True,
            )

            self.add_feature(
                df=df,
                name="MAD",
                values=pd.Series(mad, index=df.index),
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
                values=pd.Series(std_price / (mean_price + EPS), index=df.index),
                postfix=str(window),
            )

            ############################################################
            # Trend Efficiency (Kaufman ER)
            ############################################################

            change = (close - close.shift(window)).abs()

            volatility = close.diff().abs().rolling(window).sum()

            efficiency_ratio = pd.Series(change / (volatility + EPS), index=df.index)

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
                values=pd.Series(
                    1.0 - efficiency_ratio, index=df.index
                ),
                postfix=str(window),
            )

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

            self.add_feature(
                df=df,
                name="Entropy",
                values=pd.Series(entropy, index=df.index),
                postfix=str(window),
            )

            ############################################################
            # Positive Return Ratio
            ############################################################

            self.add_feature(
                df=df,
                name="PositiveRatio",
                values=pd.Series(
                    rolling.apply(lambda x: np.mean(x > 0), raw=True), index=df.index
                ),
                postfix=str(window),
            )

            ############################################################
            # Negative Return Ratio
            ############################################################

            self.add_feature(
                df=df,
                name="NegativeRatio",
                values=pd.Series(
                    rolling.apply(lambda x: np.mean(x < 0), raw=True), index=df.index
                ),
                postfix=str(window),
            )

            ############################################################
            # Trend Persistence
            ############################################################

            signs = pd.Series(np.sign(returns))

            persistence = signs == signs.shift(1)

            self.add_feature(
                df=df,
                name="Persistence",
                values=pd.Series(persistence.rolling(window).mean(), index=df.index),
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
                values=pd.Series(pos_sum / (neg_sum + EPS), index=df.index),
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
                values=pd.Series(
                    rolling_std_price / (rolling_std_returns + EPS), index=df.index
                ),
                postfix=str(window),
            )

            ############################################################
            # Tail Risk
            ############################################################

            self.add_feature(
                df=df,
                name="VaR95",
                values=pd.Series(rolling.quantile(0.05), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="CVaR95",
                values=pd.Series(
                    rolling.apply(
                        lambda x: (
                            x[x <= np.quantile(x, 0.05)].mean()
                            if np.any(x <= np.quantile(x, 0.05))
                            else np.nan
                        ),
                        raw=False,
                    ),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ############################################################
            # Outlier Frequency
            ############################################################

            rolling_mean = rolling.mean()
            rolling_std = rolling.std()

            z = (returns - rolling_mean) / (rolling_std + EPS)

            self.add_feature(
                df=df,
                name="OutlierFrequency",
                values=pd.Series((z.abs() > 2).rolling(window).mean(), index=df.index),
                postfix=str(window),
            )

            ############################################################
            # Regime Detection
            ############################################################

            self.add_feature(
                df=df,
                name="TrendingRegime",
                values=pd.Series(
                    (efficiency_ratio > 0.6).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="RangingRegime",
                values=pd.Series(
                    (efficiency_ratio < 0.3).astype(np.int8),
                    index=df.index,
                ),
                postfix=str(window),
            )

            ############################################################
            # Log Return Statistics
            ############################################################

            log_roll = log_returns.rolling(window)

            self.add_feature(
                df=df,
                name="LogMean",
                values=pd.Series(log_roll.mean(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LogStd",
                values=pd.Series(log_roll.std(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="LogSkew",
                values=pd.Series(log_roll.skew(), index=df.index),
                postfix=str(window),
            )

            ############################################################
            # Maximum Excursion
            ############################################################

            self.add_feature(
                df=df,
                name="MaxGain",
                values=pd.Series(rolling.max(), index=df.index),
                postfix=str(window),
            )

            self.add_feature(
                df=df,
                name="MaxLoss",
                values=pd.Series(rolling.min(), index=df.index),
                postfix=str(window),
            )