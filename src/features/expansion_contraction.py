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
class ExpansionContractionConfig:
    """
    Configuration for ExpansionContractionFeatures.
    """

    enabled: bool = True
    copy: bool = True
    fillna: bool = False
    dtype: str = "float32"

    ###########################################################################
    # Rolling windows
    ###########################################################################

    expansion_windows: tuple[int, ...] = (5, 10, 20, 50)

    ###########################################################################
    # Thresholds
    ###########################################################################

    def __post_init__(self) -> None:
        validate_common_config(self)

        object.__setattr__(
            self,
            "expansion_windows",
            validate_windows("expansion_windows", getattr(self, "expansion_windows")),
        )

###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class ExpansionContractionCache:
    """
    Frequently reused series in Expansion/Contraction features generator.
    """

    open: pd.Series
    high: pd.Series
    low: pd.Series
    close: pd.Series

###############################################################################
# Feature Generator
###############################################################################


class ExpansionContractionFeatures(BaseFeatureGenerator):
    """
    Production-quality expansion-contraction feature generator.

    This class computes multiple groups of expansion-contraction
    features, including:

    - expansion features
    """
    
    def __init__(
        self,
        config: ExpansionContractionConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, ExpansionContractionConfig)
        
        metadata = FeatureMetadata(
            name="ExpansionContractionFeatures",
            category="expansion-contraction",
            version="1.0.0",
            description="Expansion-Contraction feature generator.",
            feature_prefix="ExpCont",
            tags=[
                "expansion-contraction",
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
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)
        
        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        #######################################################################
        # Feature generation
        #######################################################################

        data = self._expansion_features(data)

        if self._config.fillna:
            data = self._fill_missing(data)

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        required = (
            OPEN,
            HIGH,
            LOW,
            CLOSE,
        )

        missing = [c for c in required if c not in df.columns]

        if missing:
            raise ValueError(f"Missing required columns: {missing}")

    ###############################################################################
    # Cache Builder
    ###############################################################################

    @staticmethod
    def _build_cache(
        df: pd.DataFrame,
    ) -> ExpansionContractionCache:

        close = df[CLOSE]
        high = df[HIGH]
        low = df[LOW]
        open = df[OPEN]

        ###########################################################################
        # Build cache
        ###########################################################################

        return ExpansionContractionCache(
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

    ####################################################################
    # Expansion / Contraction Features Generator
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

        feature_prefix = self._config.feature_prefix
        prefix = f"{feature_prefix}_"

        for window in self._config.expansion_windows:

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
                name=prefix + f"RangeExpansion_W{window}",
                values=candle_range / (mean_range + EPS),
            )

            self.add_feature(
                df=df,
                name=prefix + f"RangeZScore_W{window}",
                values=(candle_range - mean_range) / (std_range + EPS),
            )

            ############################################################
            # Body Expansion
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"BodyExpansion_W{window}",
                values=body / (mean_body + EPS),
            )

            self.add_feature(
                df=df,
                name=prefix + f"BodyZScore_W{window}",
                values=(body - mean_body) / (std_body + EPS),
            )

            ############################################################
            # Shadow Expansion
            ############################################################

            shadow = upper_shadow + lower_shadow

            self.add_feature(
                df=df,
                name=prefix + f"ShadowExpansion_W{window}",
                values=pd.Series(shadow / (mean_shadow + EPS)),
            )

            ############################################################
            # ATR Expansion
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"ATRExpansion_W{window}",
                values=true_range / (atr + EPS),
            )

            ############################################################
            # Expansion Flags
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"RangeExpanded_W{window}",
                values=((candle_range > mean_range + std_range).astype(np.int8)),
            )

            self.add_feature(
                df=df,
                name=prefix + f"BodyExpanded_W{window}",
                values=(body > mean_body + std_body).astype(np.int8),
            )

            ############################################################
            # Contraction Flags
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"RangeContracted_W{window}",
                values=(candle_range < mean_range - std_range).astype(np.int8),
            )

            self.add_feature(
                df=df,
                name=prefix + f"BodyContracted_W{window}",
                values=(body < mean_body - std_body).astype(np.int8),
            )

            ############################################################
            # Volatility Ratio
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"VolatilityRatio_W{window}",
                values=std_range / (mean_range + EPS),
            )

            ############################################################
            # Energy Index
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"Energy_W{window}",
                values=pd.Series(
                    df[prefix + f"RangeExpansion_W{window}"]
                    * df[prefix + f"BodyExpansion_W{window}"]
                    / (df[prefix + f"ShadowExpansion_W{window}"] + EPS),
                    index=df.index,
                ),
            )

            ############################################################
            # Compression Score
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"Compression_W{window}",
                values=pd.Series(
                    1.0 / (df[prefix + f"RangeExpansion_W{window}"] + EPS),
                    index=df.index,
                ),
            )

            ############################################################
            # Squeeze
            ############################################################

            squeeze = candle_range < mean_range * 0.6

            self.add_feature(
                df=df,
                name=prefix + f"Squeeze_W{window}",
                values=pd.Series(squeeze.astype(np.int8), index=df.index),
            )

            ############################################################
            # Expansion after Squeeze
            ############################################################

            previous_squeeze = squeeze.shift(1).fillna(False)

            self.add_feature(
                df=df,
                name=prefix + f"ExpansionAfterSqueeze_W{window}",
                values=pd.Series(
                    (previous_squeeze & (candle_range > mean_range)).astype(np.int8),
                    index=df.index,
                ),
            )

            ############################################################
            # Consecutive Expansion
            ############################################################

            expanded = candle_range > mean_range

            contracted = candle_range < mean_range

            self.add_feature(
                df=df,
                name=prefix + f"ExpansionRun_W{window}",
                values=pd.Series(
                    self._consecutive_count(expanded.fillna(False)), index=df.index
                ),
            )

            self.add_feature(
                df=df,
                name=prefix + f"ContractionRun_W{window}",
                values=pd.Series(
                    self._consecutive_count(contracted.fillna(False)), index=df.index
                ),
            )

            ############################################################
            # Expansion Velocity
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"ExpansionVelocity_W{window}",
                values=pd.Series(
                    df[prefix + f"RangeExpansion_W{window}"].diff(), index=df.index
                ),
            )

            ############################################################
            # Body / Range Synchronization
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"BodyRangeSync_W{window}",
                values=pd.Series(
                    df[prefix + f"BodyExpansion_W{window}"]
                    * df[prefix + f"RangeExpansion_W{window}"],
                    index=df.index,
                ),
            )

            ############################################################
            # Wick Dominance
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"WickDominance_W{window}",
                values=pd.Series(shadow / (body + EPS), index=df.index),
            )

            ############################################################
            # Expansion Efficiency
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"ExpansionEfficiency_W{window}",
                values=pd.Series(
                    body
                    / (candle_range + EPS)
                    * df[prefix + f"RangeExpansion_W{window}"],
                    index=df.index,
                ),
            )

            ############################################################
            # ATR Compression
            ############################################################

            atr_mean = atr.rolling(window).mean()

            self.add_feature(
                df=df,
                name=prefix + f"ATRCompression_W{window}",
                values=pd.Series(atr / (atr_mean + EPS), index=df.index),
            )

            ############################################################
            # Normalized Range Width
            ############################################################

            rolling_close = close.rolling(window).mean()

            self.add_feature(
                df=df,
                name=prefix + f"NormalizedRange_W{window}",
                values=pd.Series(candle_range / (rolling_close + EPS), index=df.index),
            )

            ############################################################
            # Expansion Momentum
            ############################################################

            self.add_feature(
                df=df,
                name=prefix + f"ExpansionMomentum_W{window}",
                values=pd.Series(
                    df[prefix + f"RangeExpansion_W{window}"]
                    * df[prefix + f"ExpansionVelocity_W{window}"],
                    index=df.index,
                ),
            )

        return df
