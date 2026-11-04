"""
===============================================================================
Cross-Sectional Features
===============================================================================

Universe-level feature engineering for the Iranian stock market.

Unlike single-symbol feature generators, this module compares symbols with
other investable symbols observed on the same trading date.

Expected input
--------------
A long-format panel DataFrame containing at least:

    Date
    Symbol
    <source feature columns>

Example
-------
        Date Symbol  ROC_5  RelativeVolume20  ATRRatio14
0  1402-01-05  فولاد   0.03              1.40       0.021
1  1402-01-05   فملی   0.01              0.90       0.018
2  1402-01-05   شپنا  -0.02              1.10       0.025

Cross-sectional statistics are calculated independently for each Date.

Design goals
------------
1. No temporal leakage
2. Date-local comparisons only
3. Configuration-driven behavior
4. Robust handling of missing and infinite values
5. Stable ranks when symbols have equal values
6. Support for market-wide and sector-relative calculations
7. Compatibility with Stage A models and Stage B XGBoost ranking
8. Preservation of original row order and DataFrame index

Planned iterations
------------------
1. Infrastructure and reusable cross-sectional utilities
2. Return and momentum rankings
3. Volume and liquidity rankings
4. Volatility and risk rankings
5. Technical-strength rankings
6. Sector-relative features
7. Cross-sectional composite features
8. Cross-sectional intelligence
===============================================================================
"""

from __future__ import annotations
from .progress import phase

from dataclasses import dataclass, fields
from typing import Literal, Sequence
from enum import Enum

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype

from config.constants import DATE_COLUMN, SYMBOL_COLUMN

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    resolve_feature_config,
    validate_common_config,
    validate_non_blank,
)

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

RankMethod = Literal[
    "average",
    "min",
    "max",
    "first",
    "dense",
]

class Market(Enum):
    UNIVERSE = "UNIVERSE"
    SECTOR = "SECTOR"
###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class CrossSectionalConfig:
    """
    Configuration for :class:`CrossSectionalFeatures`.

    Parameters
    ----------
    enabled
        Enable or disable this feature generator.

    copy
        Copy the input DataFrame before adding features.

    fillna
        Replace infinite values with NaN at the end of transformation.
        Missing cross-sectional values are not imputed automatically.

    dtype
        Floating-point dtype used for generated continuous features.

    date_column
        Trading-date column used to define cross-sectional groups.

    symbol_column
        Symbol identifier column.

    sector_column
        Optional sector identifier used by later sector-relative iterations.
        The column is not required during Iteration 1 unless
        ``require_sector_column`` is True.

    minimum_symbols
        Minimum number of valid symbols required on a given date before a
        cross-sectional statistic is considered reliable.

    minimum_valid_fraction
        Minimum fraction of the date's eligible symbols that must contain a
        valid value for a source feature.

    rank_method
        Tie-breaking method passed to ``pandas.Series.rank``.

    zscore_clip
        Optional absolute clipping threshold for cross-sectional z-scores.

    robust_zscore
        Use median/MAD-based robust z-scores instead of mean/std z-scores.

    require_sector_column
        Require ``sector_column`` during input validation.

    """

    enabled: bool = True
    copy: bool = False
    fillna: bool = True
    float_dtype: str = "float32"
    int_dtype: str = "int8"

    strict_range_validation: bool = False

    ###########################################################################
    # Panel identifiers
    ###########################################################################

    date_column: str = DATE_COLUMN

    symbol_column: str = SYMBOL_COLUMN

    sector_column: str = "Sector"

    ###########################################################################
    # Universe eligibility
    ###########################################################################

    minimum_symbols: int = 20

    minimum_valid_fraction: float = 0.70

    minimum_sector_symbols: int = 3

    ###########################################################################
    # Ranking
    ###########################################################################

    rank_method: RankMethod = "average"

    ###########################################################################
    # Robust standardization
    ###########################################################################

    robust_zscore: bool = True

    zscore_clip: float | None = 5.0

    ###########################################################################
    # Structural validation
    ###########################################################################

    require_unique_symbol_per_date: bool = True

    require_sector_column: bool = False

    # Independently selectable inference/training feature families.
    include_return_ranks: bool = True
    include_return_zscores: bool = True
    include_excess_returns: bool = True
    include_momentum_ranks: bool = True
    include_momentum_zscores: bool = True
    include_volume_ranks: bool = True
    include_volume_zscores: bool = True
    include_liquidity_ranks: bool = True
    include_liquidity_zscores: bool = True
    include_liquidity_excess: bool = True
    include_volatility_ranks: bool = True
    include_volatility_zscores: bool = True
    include_volatility_excess: bool = True
    include_downside_risk_ranks: bool = True
    include_downside_risk_zscores: bool = True
    include_risk_adjusted_ranks: bool = True
    include_risk_adjusted_zscores: bool = True
    include_technical_ranks: bool = True
    include_technical_zscores: bool = True
    include_technical_excess: bool = True

    ###############################################################################
    # Iteration 2: Return and momentum sources
    ###############################################################################

    return_feature_columns: tuple[str, ...] = (
        "MOM_Return",
        "MOM_ROC3",
        "MOM_ROC5",
    )

    momentum_feature_columns: tuple[str, ...] = (
        "MOM_RSI5",
        "MOM_RSI7",
        "MOM_MOMReturn5",
        "MOM_MOMReturn10",
        "MOM_STOCH_K14_Smooth3",
    )

    ###############################################################################
    # Source-column behavior
    ###############################################################################

    strict_source_columns: bool = True

    feature_prefix: str = "CS"

    ###############################################################################
    # Iteration 3: Volume and liquidity sources
    ###############################################################################

    volume_feature_columns: tuple[str, ...] = (
        "VOL_RelativeVolume20",
        "VOL_VolumeZScore20",
        "VOL_VolumeCompositeScore",
        "VOL_VolumeRatio5_20",
    )

    liquidity_feature_columns: tuple[str, ...] = (
        "VOL_Turnover",
        "VOL_TurnoverMA20",
        "VOL_AmihudIlliquidity20",
    )

    ###############################################################################
    # Feature polarity
    ###############################################################################

    lower_is_better_liquidity_features: tuple[str, ...] = ("VOL_AmihudIlliquidity20",)

    ###############################################################################
    # Composite requirements
    ###############################################################################

    minimum_participation_components: int = 2

    minimum_liquidity_components: int = 1

    ###############################################################################
    # Ranking direction
    ###############################################################################

    descending_liquidity_features: tuple[str, ...] = ()

    ###############################################################################
    # Iteration 4: Volatility and risk sources
    ###############################################################################

    volatility_feature_columns: tuple[str, ...] = (
        "VOLA_ATRRatio14",
        "VOLA_RealizedVol20",
        "VOLA_Parkinson20",
    )

    downside_risk_feature_columns: tuple[str, ...] = (
        "RISK_VaR95_20",
        "RISK_CVaR95_20",
        "VOLA_DownsideVolatility20",
        "RISK_MaxDrawdown20",
        "RISK_UlcerIndex20",
    )

    risk_adjusted_feature_columns: tuple[str, ...] = (
        "RISK_EfficiencyRatio20",
        "RISK_Sharpe20",
        "RISK_Sortino20",
        "RISK_Calmar20",
        "RISK_ReturnToVolatility20",
    )

    ###############################################################################
    # Feature polarity
    ###############################################################################

    lower_is_better_risk_features: tuple[str, ...] = (
        "VOLA_ATRRatio14",
        "VOLA_RealizedVol20",
        "VOLA_Parkinson20",
        "RISK_VaR95_20",
        "RISK_CVaR95_20",
        "VOLA_DownsideVolatility20",
        "RISK_MaxDrawdown20",
        "RISK_UlcerIndex20",
    )

    ###############################################################################
    # Composite requirements
    ###############################################################################

    minimum_risk_components: int = 2

    risk_quality_safety_weight: float = 0.65

    risk_quality_performance_weight: float = 0.35

    ###############################################################################
    # Iteration 5: Technical-strength sources
    ###############################################################################

    trend_feature_columns: tuple[str, ...] = (
        "TRN_TrendAgreement",
        "TRN_MeanTrendR2",
        "TRN_SlopeAcceleration_5_20",
        "TRN_TrendStrength20",
    )

    moving_average_feature_columns: tuple[str, ...] = (
        "MA_EMAAlignmentScore",
        "MA_TrendExpansion",
        "MA_MovingAverageCompositeScore",
        "MA_PriceAboveMAStack",
        "MA_MASlopeComposite",
    )

    support_resistance_feature_columns: tuple[str, ...] = (
        "SR_SupportQuality20",
        "SR_ResistanceQuality20",
        "SR_BreakoutPressure",
    )

    ichimoku_feature_columns: tuple[str, ...] = (
        "ICH_TKCrossStrength",
        "ICH_VisibleCloudPosition",
        "ICH_IchimokuTrendStrength",
        "ICH_BullishRegimeScore",
        "ICH_BearishRegimeScore",
        "ICH_TrendConfidence",
        "ICH_BullishBreakoutReadiness",
    )

    ###############################################################################
    # Technical polarity
    ###############################################################################

    lower_is_better_technical_features: tuple[str, ...] = (
        "SR_ResistanceQuality20",
        "ICH_BearishRegimeScore",
    )

    ###############################################################################
    # Group-level composite requirements
    ###############################################################################

    minimum_technical_group_components: int = 1

    ###############################################################################
    # Composite weighting
    ###############################################################################

    technical_group_weights: tuple[float, float, float, float] = (
        0.30,  # Trend
        0.20,  # Moving averages
        0.20,  # Support/resistance
        0.30,  # Ichimoku
    )

    ###############################################################################
    # Iteration 6
    # Sector-Relative Cross-Sectional Features
    ###############################################################################

    sector_return_feature_columns: tuple[str, ...] = (
        "MOM_Return",
        "MOM_ROC3",
        "MOM_ROC5",
    )

    sector_momentum_feature_columns: tuple[str, ...] = (
        "MOM_RSI7",
        "MOM_MOMReturn5",
    )

    sector_technical_feature_columns: tuple[str, ...] = (
        "TRN_TrendStrength20",
        "SR_BreakoutPressure",
        "ICH_IchimokuTrendStrength",
    )

    ###############################################################################
    # Sector validity
    ###############################################################################

    minimum_sector_symbols: int = 5

    minimum_sector_valid_fraction: float = 0.60

    ###############################################################################
    # Polarity
    ###############################################################################

    lower_is_better_sector_features: tuple[str, ...] = ()

    ###############################################################################
    # Composite requirements
    ###############################################################################

    minimum_sector_composite_components: int = 1

    sector_leadership_weights: tuple[float, float] = (
        0.60,  # Return / momentum leadership
        0.40,  # Technical leadership
    )

    ###############################################################################
    # Iteration 7
    # Composite Cross-Sectional Opportunity Features
    ###############################################################################

    ###############################################################################
    # Composite component columns
    ###############################################################################

    return_leadership_columns: tuple[str, ...] = (
        "CS_MOM_ROC3_Rank",
        "CS_MOM_ROC5_Rank",
    )

    momentum_leadership_columns: tuple[str, ...] = (
        "CS_MOM_RSI5_Rank",
        "CS_MOM_RSI7_Rank",
        "CS_MOM_MOMReturn5_Rank",
        "CS_MOM_MOMReturn10_Rank",
        "CS_MOM_STOCH_K14_Smooth3_Rank",
    )

    participation_quality_columns: tuple[str, ...] = (
        "CS_MarketParticipationScore",
        "CS_LiquidityQualityScore",
        "CS_VOL_RelativeVolume20_Rank",
        "CS_VOL_VolumeCompositeScore_Rank",
    )

    relative_risk_columns: tuple[str, ...] = (
        "CS_RiskQualityScore",
        "CS_VOLA_RealizedVol20_SafetyRank",
        "CS_RISK_CVaR95_20_SafetyRank",
        "CS_RISK_EfficiencyRatio20_QualityRank",
    )

    relative_technical_columns: tuple[str, ...] = (
        "CS_TechnicalStrengthScore",
        "CS_TrendStrengthScore",
        "CS_MovingAverageStrengthScore",
        "CS_SupportResistanceStrengthScore",
        "CS_IchimokuStrengthScore",
    )

    sector_leadership_columns: tuple[str, ...] = (
        "CS_SectorReturnLeadershipScore",
        "CS_SectorTechnicalLeadershipScore",
        "CS_SectorLeadershipScore",
    )

    # Legacy public aliases retained for older notebooks/tests.
    return_rank_columns: tuple[str, ...] | None = None
    momentum_rank_columns: tuple[str, ...] | None = None
    participation_component_columns: tuple[str, ...] | None = None
    risk_component_columns: tuple[str, ...] | None = None
    technical_component_columns: tuple[str, ...] | None = None
    sector_component_columns: tuple[str, ...] | None = None

    ###############################################################################
    # Composite requirements
    ###############################################################################

    minimum_composite_components: int = 1

    minimum_opportunity_dimensions: int = 3

    ###############################################################################
    # Overall opportunity weighting
    ###############################################################################

    opportunity_weights: tuple[float, float, float, float, float, float] = (
        0.25,  # Return leadership
        0.15,  # Momentum leadership
        0.15,  # Participation quality
        0.15,  # Risk quality
        0.20,  # Technical strength
        0.10,  # Sector leadership
    )

    ###############################################################################
    # Confirmation and penalty behavior
    ###############################################################################

    apply_participation_confirmation: bool = True

    participation_confirmation_floor: float = 0.50

    apply_risk_penalty: bool = True

    risk_penalty_strength: float = 0.25

    ###############################################################################
    # Iteration 8
    # Cross-Sectional Intelligence Features
    ###############################################################################


    ###############################################################################
    # Intelligence dimensions
    ###############################################################################

    intelligence_dimension_columns: tuple[str, ...] = (
        "CS_ReturnLeadershipScore",
        "CS_MomentumLeadershipScore",
        "CS_ParticipationQualityScore",
        "CS_RelativeRiskScore",
        "CS_RelativeTechnicalScore",
        "CS_SectorLeadershipScore",
    )
    

    ###############################################################################
    # Leadership thresholds
    ###############################################################################

    leadership_threshold: float = 0.70

    market_leader_threshold: float = 0.90

    minimum_intelligence_dimensions: int = 3

    ###############################################################################
    # Main temporal source
    ###############################################################################

    opportunity_source_column: str = "CS_CrossSectionalOpportunityScore"

    ###############################################################################
    # Rank momentum
    ###############################################################################

    rank_momentum_windows: tuple[int, ...] = (
        1,
        5,
        10,
    )

    ###############################################################################
    # Rank stability
    ###############################################################################

    rank_stability_windows: tuple[int, ...] = (
        5,
        20,
    )

    ###############################################################################
    # Relative acceleration
    ###############################################################################

    relative_acceleration_windows: tuple[tuple[int, int], ...] = ((5, 20),)

    ###############################################################################
    # Rolling-history requirements
    ###############################################################################

    rolling_min_fraction: float = 0.50


    def __post_init__(self) -> None:
        """Validate configuration values."""

        validate_common_config(self)
        for item in fields(self):
            if isinstance(item.default, bool) and not isinstance(
                getattr(self, item.name), bool
            ):
                raise TypeError(f"{item.name} must be boolean.")
        prefix = validate_non_blank("feature_prefix", self.feature_prefix)
        object.__setattr__(self, "feature_prefix", prefix)

        if not self.strict_source_columns and self.return_rank_columns is None:
            default_return_columns = type(self).__dataclass_fields__[
                "return_leadership_columns"
            ].default
            if self.return_leadership_columns == default_return_columns:
                object.__setattr__(
                    self,
                    "return_leadership_columns",
                    (f"{prefix}_ROC_3_Rank", f"{prefix}_ROC_5_Rank"),
                )

        legacy_aliases = {
            "return_rank_columns": "return_leadership_columns",
            "momentum_rank_columns": "momentum_leadership_columns",
            "participation_component_columns": "participation_quality_columns",
            "risk_component_columns": "relative_risk_columns",
            "technical_component_columns": "relative_technical_columns",
            "sector_component_columns": "sector_leadership_columns",
        }
        for alias_name, canonical_name in legacy_aliases.items():
            alias_value = getattr(self, alias_name)
            if alias_value is not None:
                object.__setattr__(self, canonical_name, alias_value)

        if prefix != "CS":
            prefix_derived_fields = (
                "return_leadership_columns",
                "momentum_leadership_columns",
                "participation_quality_columns",
                "relative_risk_columns",
                "relative_technical_columns",
                "sector_leadership_columns",
                "intelligence_dimension_columns",
            )
            dataclass_fields = type(self).__dataclass_fields__
            for field_name in prefix_derived_fields:
                configured = getattr(self, field_name)
                default = dataclass_fields[field_name].default
                if configured == default:
                    object.__setattr__(
                        self,
                        field_name,
                        tuple(
                            f"{prefix}_{column.removeprefix('CS_')}"
                            for column in configured
                        ),
                    )

            opportunity_field = dataclass_fields["opportunity_source_column"]
            if self.opportunity_source_column == opportunity_field.default:
                object.__setattr__(
                    self,
                    "opportunity_source_column",
                    f"{prefix}_CrossSectionalOpportunityScore",
                )

        for alias_name, canonical_name in legacy_aliases.items():
            if getattr(self, alias_name) is None:
                object.__setattr__(self, alias_name, getattr(self, canonical_name))

        for name in (
            "minimum_symbols",
            "minimum_sector_symbols",
            "minimum_participation_components",
            "minimum_liquidity_components",
            "minimum_risk_components",
            "minimum_technical_group_components",
            "minimum_sector_composite_components",
            "minimum_composite_components",
            "minimum_opportunity_dimensions",
            "minimum_intelligence_dimensions",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer.")

        def finite_float(name: str) -> float:
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{name} must be numeric.")
            normalized = float(value)
            if not np.isfinite(normalized):
                raise ValueError(f"{name} must be finite.")
            object.__setattr__(self, name, normalized)
            return normalized

        for name in (
            "minimum_valid_fraction",
            "participation_confirmation_floor",
            "risk_penalty_strength",
            "leadership_threshold",
            "market_leader_threshold",
        ):
            finite_float(name)

        if self.zscore_clip is not None:
            finite_float("zscore_clip")

        column_tuple_fields = (
            "return_feature_columns",
            "momentum_feature_columns",
            "volume_feature_columns",
            "liquidity_feature_columns",
            "descending_liquidity_features",
            "volatility_feature_columns",
            "downside_risk_feature_columns",
            "risk_adjusted_feature_columns",
            "lower_is_better_risk_features",
            "trend_feature_columns",
            "moving_average_feature_columns",
            "support_resistance_feature_columns",
            "ichimoku_feature_columns",
            "lower_is_better_technical_features",
            "sector_return_feature_columns",
            "sector_momentum_feature_columns",
            "sector_technical_feature_columns",
            "lower_is_better_sector_features",
            "return_leadership_columns",
            "momentum_leadership_columns",
            "participation_quality_columns",
            "relative_risk_columns",
            "relative_technical_columns",
            "sector_leadership_columns",
            "return_rank_columns",
            "momentum_rank_columns",
            "participation_component_columns",
            "risk_component_columns",
            "technical_component_columns",
            "sector_component_columns",
            "intelligence_dimension_columns",
        )
        for name in column_tuple_fields:
            configured = getattr(self, name)
            if not isinstance(configured, tuple):
                raise TypeError(f"{name} must be a tuple of column names.")
            normalized = tuple(
                validate_non_blank(name, column) for column in configured
            )
            if len(set(normalized)) != len(normalized):
                raise ValueError(f"{name} contains duplicate names.")
            object.__setattr__(self, name, normalized)

        for name in ("date_column", "symbol_column", "sector_column"):
            object.__setattr__(
                self,
                name,
                validate_non_blank(name, getattr(self, name)),
            )
        object.__setattr__(
            self,
            "opportunity_source_column",
            validate_non_blank(
                "opportunity_source_column",
                self.opportunity_source_column,
            ),
        )

        for name, expected_length in (
            ("technical_group_weights", 4),
            ("opportunity_weights", 6),
        ):
            configured = getattr(self, name)
            if not isinstance(configured, tuple):
                raise TypeError(f"{name} must be a tuple of weights.")
            if len(configured) != expected_length:
                raise ValueError(
                    f"{name} must contain exactly {expected_length} values."
                )
            weights: list[float] = []
            for weight in configured:
                if not isinstance(weight, (int, float)) or isinstance(weight, bool):
                    raise TypeError(f"{name} must contain numeric weights.")
                normalized_weight = float(weight)
                if not np.isfinite(normalized_weight):
                    raise ValueError(f"{name} must contain finite weights.")
                weights.append(normalized_weight)
            object.__setattr__(self, name, tuple(weights))

        for name, minimum in (
            ("rank_momentum_windows", 1),
            ("rank_stability_windows", 2),
        ):
            configured = getattr(self, name)
            if not isinstance(configured, tuple):
                raise TypeError(f"{name} must be a tuple of integers.")
            if any(
                not isinstance(window, int) or isinstance(window, bool)
                for window in configured
            ):
                raise TypeError(f"{name} must contain integers.")
            if any(window < minimum for window in configured):
                raise ValueError(f"{name} values must be at least {minimum}.")
            if tuple(sorted(set(configured))) != configured:
                raise ValueError(f"{name} must be unique and strictly increasing.")
            if not configured:
                raise ValueError(f"{name} cannot be empty when enabled.")

        acceleration_windows = self.relative_acceleration_windows
        if not isinstance(acceleration_windows, tuple):
            raise TypeError("relative_acceleration_windows must be a tuple of pairs.")
        for pair in acceleration_windows:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(
                    "relative_acceleration_windows must contain (short, long) pairs."
                )
            if any(
                not isinstance(window, int) or isinstance(window, bool)
                for window in pair
            ):
                raise TypeError("Relative-acceleration windows must contain integers.")
        if len(set(acceleration_windows)) != len(acceleration_windows):
            raise ValueError("relative_acceleration_windows cannot contain duplicates.")

        if self.minimum_symbols < 2:
            raise ValueError("minimum_symbols must be at least 2.")

        if self.minimum_sector_symbols < 2:
            raise ValueError("minimum_sector_symbols must be at least 2.")

        if not 0.0 < self.minimum_valid_fraction <= 1.0:
            raise ValueError("minimum_valid_fraction must be in the interval (0, 1].")

        valid_rank_methods = {
            "average",
            "min",
            "max",
            "dense",
        }

        if self.rank_method not in valid_rank_methods:
            raise ValueError(
                f"Unsupported rank_method={self.rank_method!r}. "
                f"Expected one of {sorted(valid_rank_methods)}."
            )

        if self.zscore_clip is not None and self.zscore_clip <= 0:
            raise ValueError("zscore_clip must be positive or None.")

        if not self.date_column:
            raise ValueError("date_column cannot be empty.")

        if not self.symbol_column:
            raise ValueError("symbol_column cannot be empty.")

        if len(set(self.return_feature_columns)) != len(self.return_feature_columns):
            raise ValueError("return_feature_columns contains duplicate names.")

        if len(set(self.momentum_feature_columns)) != len(
            self.momentum_feature_columns
        ):
            raise ValueError("momentum_feature_columns contains duplicate names.")

        if len(set(self.volume_feature_columns)) != len(self.volume_feature_columns):
            raise ValueError("volume_feature_columns contains duplicate names.")

        if len(set(self.liquidity_feature_columns)) != len(
            self.liquidity_feature_columns
        ):
            raise ValueError("liquidity_feature_columns contains duplicate names.")

        unknown_descending = set(self.descending_liquidity_features) - set(
            self.liquidity_feature_columns
        )

        if unknown_descending:
            raise ValueError(
                "descending_liquidity_features contains columns that are not "
                f"configured as liquidity features: {sorted(unknown_descending)}."
            )

        ###############################################################################
        # Iteration 4 validation
        ###############################################################################

        feature_groups = {
            "volatility_feature_columns": self.volatility_feature_columns,
            "downside_risk_feature_columns": self.downside_risk_feature_columns,
            "risk_adjusted_feature_columns": self.risk_adjusted_feature_columns,
        }

        for group_name, columns in feature_groups.items():
            if len(set(columns)) != len(columns):
                raise ValueError(f"{group_name} contains duplicate column names.")

        all_risk_columns = set(
            self.volatility_feature_columns
            + self.downside_risk_feature_columns
            + self.risk_adjusted_feature_columns
        )
        all_risk_column_suffixes = {
            column.split("_", 1)[-1] for column in all_risk_columns
        }

        unknown_polarity_columns = (
            set(self.lower_is_better_risk_features)
            - all_risk_columns
            - all_risk_column_suffixes
        )

        if unknown_polarity_columns:
            raise ValueError(
                "lower_is_better_risk_features contains unconfigured columns: "
                f"{sorted(unknown_polarity_columns)}."
            )

        ###############################################################################
        # Iteration 5 validation
        ###############################################################################

        technical_groups = {
            "trend_feature_columns": self.trend_feature_columns,
            "moving_average_feature_columns": self.moving_average_feature_columns,
            "support_resistance_feature_columns": self.support_resistance_feature_columns,
            "ichimoku_feature_columns": self.ichimoku_feature_columns,
        }

        for group_name, columns in technical_groups.items():
            if len(set(columns)) != len(columns):
                raise ValueError(f"{group_name} contains duplicate column names.")

        all_technical_columns = set(
            self.trend_feature_columns
            + self.moving_average_feature_columns
            + self.support_resistance_feature_columns
            + self.ichimoku_feature_columns
        )
        all_technical_column_suffixes = {
            column.split("_", 1)[-1] for column in all_technical_columns
        }

        unknown_polarity_columns = (
            set(self.lower_is_better_technical_features)
            - all_technical_columns
            - all_technical_column_suffixes
        )

        if unknown_polarity_columns:
            raise ValueError(
                "lower_is_better_technical_features contains "
                "unconfigured columns: "
                f"{sorted(unknown_polarity_columns)}."
            )

        if len(self.technical_group_weights) != 4:
            raise ValueError(
                "technical_group_weights must contain exactly four values: "
                "trend, moving average, support/resistance, and Ichimoku."
            )

        if any(weight < 0 for weight in self.technical_group_weights):
            raise ValueError("technical_group_weights cannot contain negative values.")

        if sum(self.technical_group_weights) <= 0:
            raise ValueError("technical_group_weights must have a positive total.")

        if self.minimum_technical_group_components < 1:
            raise ValueError("minimum_technical_group_components must be at least 1.")

        ###############################################################################
        # Iteration 7 validation
        ###############################################################################

        composite_column_groups = {
            "return_leadership_columns": self.return_leadership_columns,
            "momentum_leadership_columns": self.momentum_leadership_columns,
            "participation_quality_columns": self.participation_quality_columns,
            "relative_risk_columns": self.relative_risk_columns,
            "relative_technical_columns": self.relative_technical_columns,
            "sector_leadership_columns": self.sector_leadership_columns,
        }

        for group_name, columns in composite_column_groups.items():
            if len(set(columns)) != len(columns):
                raise ValueError(f"{group_name} contains duplicate column names.")

        if self.minimum_composite_components < 1:
            raise ValueError("minimum_composite_components must be at least 1.")

        if self.minimum_opportunity_dimensions < 1:
            raise ValueError("minimum_opportunity_dimensions must be at least 1.")

        if len(self.opportunity_weights) != 6:
            raise ValueError(
                "opportunity_weights must contain six values: "
                "return, momentum, participation, risk, technical, and sector."
            )

        if any(weight < 0 for weight in self.opportunity_weights):
            raise ValueError("opportunity_weights cannot contain negative values.")

        if sum(self.opportunity_weights) <= 0:
            raise ValueError("opportunity_weights must have a positive total.")

        if not 0.0 <= self.participation_confirmation_floor <= 1.0:
            raise ValueError("participation_confirmation_floor must be in [0, 1].")

        if not 0.0 <= self.risk_penalty_strength <= 1.0:
            raise ValueError("risk_penalty_strength must be in [0, 1].")

        ###############################################################################
        # Iteration 8 validation
        ###############################################################################

        if len(set(self.intelligence_dimension_columns)) != len(
            self.intelligence_dimension_columns
        ):
            raise ValueError("intelligence_dimension_columns contains duplicate names.")

        if not 0.0 <= self.leadership_threshold <= 1.0:
            raise ValueError("leadership_threshold must be in [0, 1].")

        if not 0.0 <= self.market_leader_threshold <= 1.0:
            raise ValueError("market_leader_threshold must be in [0, 1].")

        if self.market_leader_threshold < self.leadership_threshold:
            raise ValueError(
                "market_leader_threshold must be greater than or equal to "
                "leadership_threshold."
            )

        if self.minimum_intelligence_dimensions < 2:
            raise ValueError("minimum_intelligence_dimensions must be at least 2.")

        if any(window < 1 for window in self.rank_momentum_windows):
            raise ValueError("rank_momentum_windows must contain positive integers.")

        if any(window < 2 for window in self.rank_stability_windows):
            raise ValueError(
                "rank_stability_windows must contain integers of at least 2."
            )

        for short_window, long_window in self.relative_acceleration_windows:
            if short_window < 1:
                raise ValueError(
                    "Relative-acceleration short windows must be positive."
                )

            if long_window <= short_window:
                raise ValueError(
                    "Each relative-acceleration long window must be greater "
                    "than its short window."
                )

        if not self.opportunity_source_column:
            raise ValueError("opportunity_source_column cannot be empty.")


###############################################################################
# Cache
###############################################################################

@dataclass(slots=True)
class CrossSectionalCache:
    """
    Runtime data reused by the cross-sectional feature groups.

    The cache contains no future information.

    Attributes
    ----------
    date
        Date Series aligned to the panel rows.

    symbol
        Symbol Series aligned to panel rows.

    sector
        Optional sector Series.

    eligible_count
        Number of unique symbols observed on each trading date.

    eligible_row_mask
        Row-level mask indicating dates satisfying minimum universe size.

    dates
        Unique dates.

    symbols
        Unique symbols.

    """

    date: pd.Series

    symbol: pd.Series

    sector: pd.Series | None

    eligible_count: pd.Series

    eligible_row_mask: pd.Series

    dates: pd.Index

    symbols: pd.Index

###############################################################################
# Feature Generator
###############################################################################


class CrossSectionalFeatures(BaseFeatureGenerator):
    """
    Production-quality cross-sectional feature generator.

    Notes
    -----
    This class must run after individual symbol histories have been combined
    into a long-format panel.

    Cross-sectional calculations are always performed independently within
    each trading date. Therefore, no observation is compared with past or
    future dates.
    """

    def __init__(
        self,
        config: CrossSectionalConfig | None = None,
    ) -> None:
        
        self._config = resolve_feature_config(config, CrossSectionalConfig)
        
        metadata = FeatureMetadata(
                name="CrossSectionalFeatures",
                category="cross_sectional",
                description="Universe-level cross-sectional feature generator.",
                feature_prefix=self._config.feature_prefix,
                tags=("cross_sectional", "ranking", "universe"),
            )
        
        super().__init__(
            metadata=metadata,
            configuration=self._config,
        )

    ###########################################################################
    # Public API
    ###########################################################################

    @property
    def config(self) -> CrossSectionalConfig:
        """Return the generator's validated, immutable configuration."""
        return self._config

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        """
        Generate all enabled cross-sectional features.

        Parameters
        ----------
        df
            Long-format market panel. Each row represents one symbol on one
            trading date.
            
        context
            FeatureContext object defining feature context.

        Returns
        -------
        pd.DataFrame
            Input data plus generated cross-sectional features.
        """

        if not self._config.enabled:
            return self.disabled_frame(df)

        source_columns = tuple(df.columns)

        self._validate(df)
        
        data = self.prepare_frame(df, context)

        phase("building cross-sectional shared inputs")
        cache = self._build_cache(data)

        #######################################################################
        # Future iterations
        #######################################################################

        phase("cross-sectional family: return and momentum", completed=0, total=7, unit="families")
        data = self._return_momentum_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: volume and liquidity", completed=1, total=7, unit="families")
        data = self._volume_liquidity_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: volatility and risk", completed=2, total=7, unit="families")
        data = self._volatility_risk_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: technical strength", completed=3, total=7, unit="families")
        data = self._technical_strength_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: sector relative", completed=4, total=7, unit="families")
        data = self._sector_relative_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: composites", completed=5, total=7, unit="families")
        data = self._composite_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        
        phase("cross-sectional family: intelligence", completed=6, total=7, unit="families")
        data = self._cross_sectional_intelligence(data, cache)

        phase("cross-sectional families computed; finalizing features", completed=7, total=7, unit="families")
        data = self.finalize_frame(data, source_columns)
        if self._config.fillna:
            data = self._sanitize(data, self.generated_features)
        return data

    @staticmethod
    def _sanitize(
        df: pd.DataFrame,
        generated_columns: Sequence[str],
    ) -> pd.DataFrame:
        """Replace infinities only in generated columns, preserving source data."""
        result = df.copy()
        columns = [column for column in generated_columns if column in result]
        if columns:
            result.loc[:, columns] = result.loc[:, columns].replace(
                [np.inf, -np.inf], np.nan
            )
        return result

    ###########################################################################
    # Validation
    ###########################################################################

    def _validate(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Validate the market-panel structure.

        This supplements BaseFeatureGenerator's generic frame validation with
        cross-sectional requirements.
        """

        #######################################################################
        # Generic BaseFeatureGenerator contract
        #######################################################################

        self._validate_frame_contract(df)

        if df.empty:
            raise ValueError(
                "Cross-sectional input cannot be empty."
            )

        #######################################################################
        # Required panel identifiers
        #######################################################################

        required_columns = {
            self._config.date_column,
            self._config.symbol_column,
        }

        if self._config.require_sector_column:
            required_columns.add(
                self._config.sector_column
            )

        missing = sorted(
            required_columns
            - set(df.columns)
        )

        if missing:
            raise ValueError(
                "Missing required cross-sectional "
                f"columns: {missing}."
            )

        output_namespace = f"{self._config.feature_prefix}_"
        collisions = sorted(
            column
            for column in df.columns
            if isinstance(column, str) and column.startswith(output_namespace)
        )
        if collisions:
            raise ValueError(
                "Cross-sectional feature columns would be overwritten: "
                f"{collisions}."
            )

        date_column = self._config.date_column
        symbol_column = self._config.symbol_column

        #######################################################################
        # Daily date contract
        #######################################################################

        dates = df[date_column]

        if not is_datetime64_any_dtype(dates.dtype):
            raise TypeError(
                f"{date_column!r} must use a datetime64 dtype."
            )

        #######################################################################
        # Missing identifiers
        #######################################################################

        if df[date_column].isna().any():

            count = int(
                df[date_column]
                .isna()
                .sum()
            )

            raise ValueError(
                f"{date_column!r} contains "
                f"{count} missing values."
            )

        if not dates.eq(dates.dt.normalize()).all():
            raise ValueError(
                f"{date_column!r} must contain normalized daily dates."
            )

        if df[symbol_column].isna().any():

            count = int(
                df[symbol_column]
                .isna()
                .sum()
            )

            raise ValueError(
                f"{symbol_column!r} contains "
                f"{count} missing values."
            )

        #######################################################################
        # Blank symbols
        #######################################################################

        symbol_strings = (
            df[symbol_column]
            .astype("string")
            .str.strip()
        )

        if symbol_strings.eq("").any():
            raise ValueError(
                "Symbol column contains blank identifiers."
            )

        #######################################################################
        # Unique date-symbol observations
        #######################################################################

        if self._config.require_unique_symbol_per_date:

            duplicate_mask = df.duplicated(
                subset=[
                    date_column,
                    symbol_column,
                ],
                keep=False,
            )

            if duplicate_mask.any():

                examples = (
                    df.loc[
                        duplicate_mask,
                        [
                            date_column,
                            symbol_column,
                        ],
                    ]
                    .head(5)
                    .to_dict("records")
                )

                raise ValueError(
                    "Each date-symbol pair must be unique. "
                    f"Examples: {examples}."
                )

        #######################################################################
        # Universe size
        #######################################################################

        symbol_count = (
            df.groupby(
                date_column,
                sort=False,
                observed=True,
            )[symbol_column]
            .nunique()
        )

        if symbol_count.empty:
            raise ValueError(
                "No trading-date groups were found."
            )

        maximum_symbols = int(
            symbol_count.max()
        )

        if maximum_symbols < self._config.minimum_symbols:
            raise ValueError(
                "No trading date contains enough symbols "
                "for cross-sectional calculations. "
                f"Required={self._config.minimum_symbols}, "
                f"maximum observed={maximum_symbols}."
            )

    ###########################################################################
    # Cache Builder
    ###########################################################################

    def _build_cache(
        self,
        df: pd.DataFrame,
    ) -> CrossSectionalCache:
        """
        Build reusable same-date universe metadata.
        """

        date_column = self._config.date_column
        symbol_column = self._config.symbol_column

        date = df[date_column]

        symbol = df[symbol_column]

        #######################################################################
        # Optional sector information
        #######################################################################

        sector: pd.Series | None = None

        if self._config.sector_column in df.columns:
            sector = df[
                self._config.sector_column
            ]

        #######################################################################
        # Number of eligible symbols per date
        #######################################################################

        eligible_count = (
            df.groupby(
                date_column,
                sort=False,
                observed=True,
            )[symbol_column]
            .nunique()
            .astype(np.int32)
        )

        eligible_dates = (
            eligible_count.index[
                eligible_count
                >= self._config.minimum_symbols
            ]
        )

        eligible_row_mask = (
            date.isin(
                eligible_dates
            )
        )

        return CrossSectionalCache(
            date=date,
            symbol=symbol,
            sector=sector,
            eligible_count=eligible_count,
            eligible_row_mask=eligible_row_mask,
            dates=pd.Index(
                date.drop_duplicates(),
                name=date_column,
            ),
            symbols=pd.Index(
                symbol.drop_duplicates(),
                name=symbol_column,
            ),
        )
    
    ###########################################################################
    # Source Validation
    ###########################################################################

    ###########################################################################
    # Source Feature Retrieval
    ###########################################################################

    @staticmethod
    def _to_numeric(
        series: pd.Series,
    ) -> pd.Series:
        """
        Convert a source feature to numeric and replace infinities with NaN.
        """

        return pd.to_numeric(
            series,
            errors="coerce",
        ).replace(
            [np.inf, -np.inf],
            np.nan,
        )

    ###########################################################################
    # Universe Eligibility
    ###########################################################################

    def _valid_group_mask(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Return a row-level mask for sufficiently populated date groups.

        A date is valid only when:

        1. The date contains at least ``minimum_symbols`` eligible symbols.
        2. The source feature's non-missing coverage meets
           ``minimum_valid_fraction``.
        """

        numeric = self._to_numeric(values)

        valid_count = (
            numeric.notna()
            .groupby(
                cache.date,
                sort=False,
                observed=True,
            )
            .transform("sum")
        )

        universe_count = cache.date.map(cache.eligible_count)

        required_valid_count = pd.Series(np.ceil(
            universe_count.astype(np.float64) * self._config.minimum_valid_fraction
        ))

        return cache.eligible_row_mask & (valid_count >= required_valid_count)

    ###############################################################################
    # Sector Group Validity
    ###############################################################################

    def _valid_sector_group_mask(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Determine whether each date-sector cross-section is sufficiently populated.

        A sector group is valid when:

        1. sector information exists;
        2. at least minimum_sector_symbols belong to the date-sector group;
        3. enough symbols have valid source values according to
           minimum_sector_valid_fraction.
        """

        if cache.sector is None:
            return pd.Series(
                False,
                index=values.index,
                dtype=bool,
            )

        numeric = self._to_numeric(values)

        group_keys = [
            cache.date,
            cache.sector,
        ]

        ###########################################################################
        # Total symbols in each date-sector group
        ###########################################################################

        sector_size = cache.symbol.groupby(
            group_keys,
            sort=False,
            observed=True,
        ).transform("nunique")

        ###########################################################################
        # Valid values for this source
        ###########################################################################

        valid_count = (
            numeric.notna()
            .groupby(
                group_keys,
                sort=False,
                observed=True,
            )
            .transform("sum")
        )

        required_valid = pd.Series(np.ceil(
            sector_size.astype(np.float64) * self._config.minimum_sector_valid_fraction
        ))

        ###########################################################################
        # Sector itself must be available
        ###########################################################################

        sector_available = cache.sector.notna() & cache.sector.astype(
            "string"
        ).str.strip().ne("")

        return (
            sector_available
            & (sector_size >= self._config.minimum_sector_symbols)
            & (valid_count >= required_valid)
        )
    
    ###############################################################################
    # Sector Percentile Rank
    ###############################################################################

    def _percentile_rank(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        *,
        ascending: bool = True,
        market: Market = Market.UNIVERSE
    ) -> pd.Series:
        """
        Calculate a date-local percentile rank in [0, 1].

        Parameters
        ----------
        values
            Source feature aligned with the panel rows.

        cache
            Cross-sectional cache.

        ascending
            When True, larger source values receive larger percentile ranks.
            Set False when lower source values are preferable.

        Returns
        -------
        pd.Series
            Percentile rank aligned with the input rows. Invalid dates remain
            NaN rather than receiving an artificial neutral score.
        """

        numeric = self._to_numeric(values)

        group_keys: list
        valid_group: pd.Series

        if market == Market.SECTOR:
            if cache.sector is None:
                return pd.Series(
                    np.nan,
                    index=values.index,
                    dtype=np.float64,
                )
            else:
                group_keys = [cache.date, cache.sector]
                valid_group = self._valid_sector_group_mask(numeric, cache)
        else:
            group_keys = [cache.date]
            valid_group = self._valid_group_mask(numeric, cache)

        grouped = numeric.groupby(
            group_keys,
            sort=False,
            observed=True,
        )

        ordinal_rank = grouped.rank(
            method=self._config.rank_method,
            pct=False,
            ascending=ascending,
            na_option="keep",
        )

        valid_count = numeric.notna().groupby(
            group_keys,
            sort=False,
            observed=True,
        ).transform("sum")
        distinct_count = grouped.transform("nunique")

        rank_min = ordinal_rank.groupby(
            group_keys, sort=False, observed=True
        ).transform("min")
        rank_max = ordinal_rank.groupby(
            group_keys, sort=False, observed=True
        ).transform("max")
        denominator = (rank_max - rank_min).where(rank_max.gt(rank_min))
        rank = (ordinal_rank - rank_min) / denominator

        neutral_group = valid_count.le(1) | distinct_count.le(1)
        rank = rank.mask(neutral_group & numeric.notna(), 0.5)

        return rank.where(valid_group, np.nan)
    
    ###########################################################################
    # Standard Cross-Sectional Z-Score
    ###########################################################################

    def _standard_zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        market: Market = Market.UNIVERSE,
    ) -> pd.Series:
        """
        Calculate mean/std-based cross-sectional z-score within each same-date karket/sector.
        """

        numeric = self._to_numeric(values)

        group_keys: list
        valid_group: pd.Series

        if market == Market.SECTOR:
            if cache.sector is None:
                return pd.Series(
                    np.nan,
                    index=values.index,
                    dtype=np.float64,
                )
            else:
                group_keys = [cache.date, cache.sector]
                valid_group = self._valid_sector_group_mask(numeric, cache)
        else:
            group_keys = [cache.date]
            valid_group = self._valid_group_mask(numeric, cache)

        grouped = numeric.groupby(
            group_keys,
            sort=False,
            observed=True,
        ) 

        mean = grouped.transform("mean")

        std = grouped.transform("std")

        zscore = (numeric - mean) / (std + EPS)

        zscore = zscore.where(std > EPS)

        zscore = zscore.where(valid_group)

        if self._config.zscore_clip is not None:
            zscore = zscore.clip(
                -self._config.zscore_clip,
                self._config.zscore_clip,
            )

        return zscore
    
    ###############################################################################
    # Robust Sector Z-Score
    ###############################################################################

    def _robust_zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        market: Market = Market.UNIVERSE,
    ) -> pd.Series:
        """
        Calculate median/MAD-based cross-sectional z-scores within each same-date market/sector.
        
        The factor 1.4826 makes MAD approximately comparable to standard
        deviation for normally distributed values.
        """

        numeric = self._to_numeric(values)

        group_keys: list
        valid_group: pd.Series
        
        if market == Market.SECTOR:
            if cache.sector is None:
                return pd.Series(
                    np.nan,
                    index=values.index,
                    dtype=np.float64,
                )
            else:
                group_keys = [cache.date, cache.sector]
                valid_group = self._valid_sector_group_mask(numeric, cache)
        else:
            group_keys = [cache.date]
            valid_group = self._valid_group_mask(numeric, cache)

        grouped = numeric.groupby(
            group_keys,
            sort=False,
            observed=True,
        )

        median = grouped.transform("median")

        absolute_deviation = (numeric - median).abs()

        mad = absolute_deviation.groupby(
            group_keys,
            sort=False,
            observed=True,
        ).transform("median")

        robust_scale = 1.4826 * mad

        zscore = (numeric - median) / (robust_scale + EPS)

        zscore = zscore.where(robust_scale > EPS)

        zscore = zscore.where(valid_group)

        if self._config.zscore_clip is not None:
            zscore = zscore.clip(
                -self._config.zscore_clip,
                self._config.zscore_clip,
            )

        return zscore
    
    ###########################################################################
    # Configured Cross-Sectional Z-Score
    ###########################################################################

    def _zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        market: Market = Market.UNIVERSE,
    ) -> pd.Series:
        """
        Calculate the configured date-local z-score.
        """

        if self._config.robust_zscore:
            return self._robust_zscore(
                values,
                cache,
                market = market,
            )

        return self._standard_zscore(
            values,
            cache,
            market = market,
        )

    ###########################################################################
    # Cross-Sectional Demeaning
    ###########################################################################

    def _demean(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        market: Market = Market.UNIVERSE,
    ) -> pd.Series:
        """
        Subtract the same-date sector/market mean from each observation.

        Positive values mean the stock exceeds its sector/market average.
        """

        numeric = self._to_numeric(values)

        group_keys: list
        valid_group: pd.Series

        if market == Market.SECTOR:
            if cache.sector is None:
                return pd.Series(
                    np.nan,
                    index=values.index,
                    dtype=np.float64,
                )
            else:
                group_keys = [cache.date, cache.sector]
                valid_group = self._valid_sector_group_mask(numeric, cache)
        else:
            group_keys = [cache.date]
            valid_group = self._valid_group_mask(numeric, cache)

        group_mean = numeric.groupby(
            group_keys,
            sort=False,
            observed=True,
        ).transform("mean")


        return (numeric - group_mean).where(valid_group)

    ###############################################################################
    # Risk Polarity Utility
    ###############################################################################

    @staticmethod
    def _align_polarity(
        values: pd.Series,
        *,
        lower_is_better: bool,
    ) -> pd.Series:
        """
        Align a feature so larger values always represent a better outcome.

        Parameters
        ----------
        values
            Cross-sectional score or excess value.

        lower_is_better
            Whether lower raw source values represent a more desirable state.

        Returns
        -------
        pd.Series
            Directionally aligned values.

        Examples
        --------
        Raw volatility:
            Lower is safer, so its z-score is inverted.

        Sharpe ratio:
            Higher is better, so its z-score is unchanged.
        """

        if lower_is_better:
            return -values

        return values

    @staticmethod
    def _configured_as_lower_is_better(
        source_name: str,
        configured_names: Sequence[str],
    ) -> bool:
        """Match canonical source names and accepted legacy suffix aliases."""
        return any(
            source_name == configured
            or configured.endswith(f"_{source_name}")
            or source_name.endswith(f"_{configured}")
            for configured in configured_names
        )

    @staticmethod
    def _cross_sectional_name(name: str, postfix: str) -> str:
        # return '_'.join(name.split('_')[1:]) + '_' + postfix

        return name + "_" + postfix

    ###############################################################################
    # Source Resolution
    ###############################################################################

    def _resolve_source_features(
        self,
        df: pd.DataFrame,
        names: Sequence[str],
        *,
        context: str,
    ) -> tuple[str, ...]:
        """
        Resolve configured upstream source features.

        Parameters
        ----------
        df
            Current feature panel.

        names
            Configured source feature names.

        context
            Human-readable feature-family name used in error messages.

        Returns
        -------
        tuple[str, ...]
            Source names available in the current frame.

        Notes
        -----
        A source may exist either as:

            <name>

        or as the generator-prefixed form:

            CS_<name>

        although upstream features will ordinarily be unprefixed from the
        perspective of this generator.
        """

        existing: list[str] = []
        missing: list[str] = []

        aliases = {
            "MOM_Return": ("Return",),
            "MOM_ROC3": ("ROC_3", "ROC3"),
            "MOM_ROC5": ("ROC_5", "ROC5"),
            "VOL_RelativeVolume20": ("RelativeVolume20",),
            "VOLA_ATRRatio14": ("ATRRatio14",),
            "TRN_TrendAgreement": ("TrendConsistency",),
            "TRN_TrendStrength20": ("TrendConsistency",),
        }
        for name in names:
            candidates = (name, *aliases.get(name, ()))
            resolved = next((candidate for candidate in candidates if candidate in df), None)
            if resolved is not None:
                existing.append(resolved)
            else:
                missing.append(name)

        if missing and self._config.strict_source_columns:
            raise ValueError(f"{context} requires missing source features: {missing}.")

        return tuple(dict.fromkeys(existing))

    ###############################################################################
    # Return Cross-Sectional Features
    ###############################################################################

    def _get_optional_source(
        self,
        df: pd.DataFrame,
        source_name: str,
    ) -> pd.Series | None:
        """Return a source feature or skip it when non-strict source mode is active."""
        if source_name in df.columns:
            return df[source_name]
        if self._config.strict_source_columns:
            raise KeyError(source_name)
        return None

    def _generate_return_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate cross-sectional representations of one return feature.

        Produced Features
        -----------------
        CS_<source>_Rank

        CS_<source>_ZScore

        CS_<source>_Excess
        """

        ###########################################################################
        # Retrieve source using BaseFeatureGenerator
        ###########################################################################

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        ###########################################################################
        # 1. Percentile rank
        ###########################################################################

        if self._config.include_return_ranks:
            rank = self._percentile_rank(source, cache, ascending=True)
            self._add_feature(
                df, self._cross_sectional_name(source_name, "Rank"), rank,
                normalized=True, valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # 2. Cross-sectional z-score
        ###########################################################################

        if self._config.include_return_zscores:
            self._add_feature(
                df,
                self._cross_sectional_name(source_name, "ZScore"),
                self._zscore(source, cache),
            )

        ###########################################################################
        # 3. Excess return
        ###########################################################################

        if self._config.include_excess_returns:
            self._add_feature(
                df,
                self._cross_sectional_name(source_name, "Excess"),
                self._demean(source, cache),
            )

    ###############################################################################
    # Momentum Cross-Sectional Features
    ###############################################################################

    def _generate_momentum_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate relative momentum features for one upstream momentum indicator.

        Produced Features
        -----------------
        CS_<source>_Rank

        CS_<source>_ZScore
        """

        ###########################################################################
        # Retrieve upstream feature
        ###########################################################################

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        ###########################################################################
        # 1. Percentile rank
        ###########################################################################

        if self._config.include_momentum_ranks:
            rank = self._percentile_rank(source, cache, ascending=True)
            self._add_feature(
                df, self._cross_sectional_name(source_name, "Rank"), rank,
                normalized=True, valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # 2. Cross-sectional z-score
        ###########################################################################

        if self._config.include_momentum_zscores:
            self._add_feature(
                df, self._cross_sectional_name(source_name, "ZScore"),
                self._zscore(source, cache),
            )

    ###############################################################################
    # Volume Cross-Sectional Features
    ###############################################################################

    def _generate_volume_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate relative volume features for one upstream source.

        Produced Features
        -----------------
        CS_<source>_Rank
        CS_<source>_ZScore
        """

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        ###########################################################################
        # 1. Percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=True,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "Rank"),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Cross-sectional z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "ZScore"),
            zscore,
        )

    ###############################################################################
    # Liquidity Cross-Sectional Features
    ###############################################################################

    def _generate_liquidity_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate cross-sectional liquidity features.

        Produced Features
        -----------------
        CS_<source>_LiquidityRank
        CS_<source>_LiquidityZScore
        CS_<source>_LiquidityExcess

        All generated features use a consistent polarity:

            larger value = better liquidity
        """

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        lower_is_better = self._configured_as_lower_is_better(
            source_name, self._config.lower_is_better_liquidity_features
        )

        ###########################################################################
        # 1. Liquidity percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "LiquidityRank"),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Liquidity z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "LiquidityZScore"),
            zscore,
        )

        ###########################################################################
        # 3. Liquidity excess
        ###########################################################################

        excess = self._demean(
            source,
            cache,
        )

        excess = self._align_polarity(
            excess,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "LiquidityExcess"),
            excess,
        )

    ###############################################################################
    # Volatility Cross-Sectional Features
    ###############################################################################

    def _generate_volatility_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate cross-sectional volatility safety features.

        Produced Features
        -----------------
        CS_<source>_SafetyRank
        CS_<source>_SafetyZScore
        CS_<source>_SafetyExcess

        All generated outputs use:

            larger value = safer relative volatility profile
        """

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        lower_is_better = self._configured_as_lower_is_better(
            source_name, self._config.lower_is_better_risk_features
        )

        ###########################################################################
        # 1. Safety percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "SafetyRank"),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Safety z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "SafetyZScore"),
            zscore,
        )

        ###########################################################################
        # 3. Safety excess
        ###########################################################################

        excess = self._demean(
            source,
            cache,
        )

        excess = self._align_polarity(
            excess,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "SafetyExcess"),
            excess,
        )

    ###############################################################################
    # Downside Risk Cross-Sectional Features
    ###############################################################################

    def _generate_downside_risk_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate downside-risk safety features.

        Produced Features
        -----------------
        CS_<source>_SafetyRank
        CS_<source>_SafetyZScore
        """

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        lower_is_better = self._configured_as_lower_is_better(
            source_name, self._config.lower_is_better_risk_features
        )

        ###########################################################################
        # 1. Safety rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "SafetyRank"),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Safety z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "SafetyZScore"),
            zscore,
        )

    ###############################################################################
    # Risk-Adjusted Performance Features
    ###############################################################################

    def _generate_risk_adjusted_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate cross-sectional risk-adjusted quality features.

        Produced Features
        -----------------
        CS_<source>_QualityRank
        CS_<source>_QualityZScore
        """

        source = self._get_optional_source(df, source_name)
        if source is None:
            return

        lower_is_better = self._configured_as_lower_is_better(
            source_name, self._config.lower_is_better_risk_features
        )

        ###########################################################################
        # 1. Quality percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "QualityRank"),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Quality z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(source_name, "QualityZScore"),
            zscore,
        )

    ###############################################################################
    # Generic Technical Feature Generator
    ###############################################################################

    def _generate_technical_source(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate cross-sectional technical-strength representations
        for one upstream technical feature.

        Produced Features
        -----------------
        CS_<source>_StrengthRank
        CS_<source>_StrengthZScore

        Optionally:
        CS_<source>_StrengthExcess

        Polarity
        --------
        Larger generated values always mean more constructive technical strength.
        """

        source = df[source_name]

        lower_is_better = self._configured_as_lower_is_better(
            source_name, self._config.lower_is_better_technical_features
        )

        ###########################################################################
        # 1. Strength percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "StrengthRank",
            ),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Strength z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "StrengthZScore",
            ),
            zscore,
        )

        ###########################################################################
        # 3. Strength excess
        ###########################################################################

        excess = self._demean(
            source,
            cache,
        )

        excess = self._align_polarity(
            excess,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "StrengthExcess",
            ),
            excess,
        )

    ###############################################################################
    # Generic Sector-Relative Source Generator
    ###############################################################################

    def _generate_sector_source(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        source_name: str,
    ) -> None:
        """
        Generate same-sector relative representations for one upstream feature.

        Produced Features
        -----------------
        CS_<source>_SectorRank

        CS_<source>_SectorZScore

        CS_<source>_SectorExcess

        Polarity
        --------
        Larger generated values represent stronger sector-relative behavior.
        """

        source = df[source_name]

        lower_is_better = source_name in self._config.lower_is_better_sector_features

        ###########################################################################
        # 1. Sector percentile rank
        ###########################################################################

        rank = self._percentile_rank(
            source,
            cache,
            ascending=not lower_is_better,
            market=Market.SECTOR,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "SectorRank",
            ),
            rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Sector z-score
        ###########################################################################

        zscore = self._zscore(
            source,
            cache,
            market=Market.SECTOR,
        )

        zscore = self._align_polarity(
            zscore,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "SectorZScore",
            ),
            zscore,
        )

        ###########################################################################
        # 3. Sector excess
        ###########################################################################

        excess = self._demean(
            source,
            cache,
            market=Market.SECTOR,
        )

        excess = self._align_polarity(
            excess,
            lower_is_better=lower_is_better,
        )

        self._add_feature(
            df,
            self._cross_sectional_name(
                source_name,
                "SectorExcess",
            ),
            excess,
        )

    ###############################################################################
    # Generated Feature Resolution
    ###############################################################################

    def _resolve_generated_features(
        self,
        df: pd.DataFrame,
        names: Sequence[str],
    ) -> tuple[str, ...]:
        """
        Return logical generated-feature names that are currently available.

        Availability is checked through BaseFeatureGenerator._get_feature(), so
        features may exist either in the DataFrame or in the active feature batch.
        """

        resolved: list[str] = []

        for name in names:
            try:
                self._get_feature(
                    df,
                    name,
                )

            except ValueError:
                continue

            resolved.append(name)

        return tuple(resolved)

    ###############################################################################
    # Bounded Composite Utility
    ###############################################################################

    def _mean_generated_features(
        self,
        df: pd.DataFrame,
        names: Sequence[str],
        *,
        minimum_components: int = 1,
    ) -> pd.Series:
        """
        Compute the row-wise mean of previously generated bounded features.

        Parameters
        ----------
        df
            Active feature frame.

        names
            Logical feature names without the generator prefix.

            Example:
                [
                    "RelativeVolume20_Rank",
                    "Turnover_LiquidityRank",
                ]

        minimum_components
            Minimum number of non-missing component values required.

        Notes
        -----
        Uses BaseFeatureGenerator._get_features(), therefore components may still
        reside in the active feature batch and need not yet physically exist in df.
        """

        if minimum_components < 1:
            raise ValueError("minimum_components must be at least 1.")

        available_names = self._resolve_generated_features(df, names)

        if not available_names:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        features = self._get_features(
            df,
            list(available_names),
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan,
        )

        valid_count = features.notna().sum(axis=1)

        result = features.mean(
            axis=1,
            skipna=True,
        ).where(valid_count >= minimum_components)

        return result

    ###############################################################################
    # Weighted Generated-Feature Composite
    ###############################################################################

    def _weighted_generated_features(
        self,
        df: pd.DataFrame,
        *,
        groups: Sequence[
            tuple[
                Sequence[str],
                float,
            ]
        ],
        minimum_components: int = 1,
    ) -> pd.Series:
        """
        Combine groups of previously generated bounded features.

        Parameters
        ----------
        df
            Active feature frame.

        groups
            Sequence of:

                (logical feature names, group weight)

        minimum_components
            Minimum total number of valid feature components required per row.

        Notes
        -----
        Group means are calculated first.

        Available group weights are then renormalized independently for each row.

        Generated features may still reside in BaseFeatureGenerator's active batch.
        """

        if minimum_components < 1:
            raise ValueError("minimum_components must be at least 1.")

        weighted_sum = pd.Series(
            0.0,
            index=df.index,
            dtype=np.float64,
        )

        available_weight = pd.Series(
            0.0,
            index=df.index,
            dtype=np.float64,
        )

        total_valid_components = pd.Series(
            0,
            index=df.index,
            dtype=np.int16,
        )

        ###########################################################################
        # Process each logical group
        ###########################################################################

        for names, weight in groups:
            if weight <= 0 or not names:
                continue

            available_names = self._resolve_generated_features(df, names)
            if not available_names:
                continue

            features = self._get_features(
                df,
                list(available_names),
            )

            features = (
                features.replace(
                    [np.inf, -np.inf],
                    np.nan,
                )
                .clip(
                    lower=0.0,
                    upper=1.0,
                )
            )

            component_count = features.notna().sum(axis=1)

            group_score = features.mean(
                axis=1,
                skipna=True,
            ).where(component_count > 0)

            valid_group = group_score.notna()

            weighted_sum = weighted_sum.add(
                group_score.fillna(0.0) * float(weight),
                fill_value=0.0,
            )

            available_weight = available_weight.add(
                valid_group.astype(np.float64) * float(weight),
                fill_value=0.0,
            )

            total_valid_components = total_valid_components + component_count.astype(
                np.int16
            )

        ###########################################################################
        # Normalize available weights
        ###########################################################################

        result = weighted_sum / available_weight.replace(
            0.0,
            np.nan,
        )

        result = result.where(total_valid_components >= minimum_components)

        return result.clip(
            0.0,
            1.0,
        )

    ###############################################################################
    # Bounded Generated Composite
    ###############################################################################

    def _bounded_generated_mean(
        self,
        df: pd.DataFrame,
        names: Sequence[str],
        *,
        minimum_components: int | None = None,
    ) -> pd.Series:
        """
        Calculate the mean of previously generated bounded cross-sectional scores.

        Generated components may still exist inside the active feature batch.
        """

        resolved = self._resolve_generated_features(
            df,
            names,
        )

        if not resolved:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        values = pd.DataFrame(
            {
                name: self._get_feature(df, name)
                for name in resolved
            },
            index=df.index,
        )

        values = (
            values.replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

        required = (
            minimum_components
            if minimum_components is not None
            else self._config.minimum_composite_components
        )

        valid_count = values.notna().sum(axis=1)

        score = values.mean(
            axis=1,
            skipna=True,
        ).where(valid_count >= required)

        return score
    
    ###############################################################################
    # Market Participation Composite
    ###############################################################################

    def _market_participation_score(
        self,
        df: pd.DataFrame,
        volume_sources: Sequence[str],
    ) -> pd.Series:
        """
        Aggregate volume participation ranks into a bounded [0, 1] score.

        Higher values indicate stronger-than-market trading participation.
        """

        rank_names = [
            self._cross_sectional_name(source_name, "Rank")
            for source_name in volume_sources
        ]

        return self._mean_generated_features(
            df,
            rank_names,
            minimum_components=self._config.minimum_participation_components,
        )

    ###############################################################################
    # Liquidity Quality Composite
    ###############################################################################

    def _liquidity_quality_score(
        self,
        df: pd.DataFrame,
        liquidity_sources: Sequence[str],
    ) -> pd.Series:
        """
        Aggregate same-date liquidity ranks.

        Higher values always represent better relative liquidity.
        """

        rank_names = [
            self._cross_sectional_name(source_name, "LiquidityRank")
            for source_name in liquidity_sources
        ]

        return self._mean_generated_features(
            df,
            rank_names,
            minimum_components=self._config.minimum_liquidity_components,
        )

    ###############################################################################
    # Risk Quality Composite
    ###############################################################################

    def _risk_quality_score(
        self,
        df: pd.DataFrame,
        *,
        volatility_sources: Sequence[str],
        downside_sources: Sequence[str],
        risk_adjusted_sources: Sequence[str],
    ) -> pd.Series:
        """
        Build overall cross-sectional risk quality.

        Components
        ----------
        Safety group:
            volatility safety ranks
            downside-risk safety ranks

        Performance-quality group:
            risk-adjusted return ranks

        Output
        ------
        [0, 1]

        Larger values indicate a better relative risk profile.
        """

        ###########################################################################
        # Safety ranks
        ###########################################################################

        safety_names: list[str] = []

        safety_names.extend(
            self._cross_sectional_name(source_name, "SafetyRank")
            for source_name in volatility_sources
        )

        safety_names.extend(
            self._cross_sectional_name(source_name, "SafetyRank")
            for source_name in downside_sources
        )

        ###########################################################################
        # Risk-adjusted quality ranks
        ###########################################################################

        quality_names: list[str] = []

        quality_names.extend(
            self._cross_sectional_name(source_name, "QualityRank")
            for source_name in risk_adjusted_sources
        )

        ###########################################################################
        # Composite
        ###########################################################################

        return self._weighted_generated_features(
            df,
            groups=(
                (
                    safety_names,
                    self._config.risk_quality_safety_weight,
                ),
                (
                    quality_names,
                    self._config.risk_quality_performance_weight,
                ),
            ),
            minimum_components=self._config.minimum_risk_components,
        )

    ###############################################################################
    # Technical Group Composite
    ###############################################################################

    def _technical_group_score(
        self,
        df: pd.DataFrame,
        source_names: Sequence[str],
    ) -> pd.Series:
        """
        Build an equal-weight technical group score from generated strength ranks.

        Generated rank features may still reside in the active feature batch.
        """

        rank_names = [
            self._cross_sectional_name(
                source,
                "StrengthRank",
            )
            for source in source_names
        ]

        return self._mean_generated_features(
            df,
            rank_names,
            minimum_components=self._config.minimum_technical_group_components,
        )

    ###############################################################################
    # Technical Family Generator
    ###############################################################################

    def _generate_technical_group(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        *,
        configured_sources: Sequence[str],
        context: str,
        score_name: str,
    ) -> tuple[str, ...]:
        """
        Generate one complete technical family.

        Returns
        -------
        tuple[str, ...]
            Resolved upstream source names.
        """

        sources = self._resolve_source_features(
            df,
            configured_sources,
            context=context,
        )

        ###########################################################################
        # Individual source representations
        ###########################################################################

        for source_name in sources:
            self._generate_technical_source(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Group-level score
        ###########################################################################

        if sources:
            score = self._technical_group_score(
                df,
                sources,
            )

            self._add_feature(
                df,
                score_name,
                score,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        return sources

    ###############################################################################
    # Overall Technical Strength Composite
    ###############################################################################

    def _overall_technical_strength_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Combine technical-family scores into one cross-sectional technical
        strength measure.

        Default weights
        ---------------
        Trend               30%
        Moving averages     20%
        Support/resistance  20%
        Ichimoku            30%
        """

        (
            trend_weight,
            moving_average_weight,
            support_resistance_weight,
            ichimoku_weight,
        ) = self._config.technical_group_weights

        groups: list[
            tuple[
                Sequence[str],
                float,
            ]
        ] = []

        ###########################################################################
        # Include only scores that were generated
        ###########################################################################

        candidate_groups = (
            (
                "TrendStrengthScore",
                trend_weight,
            ),
            (
                "MovingAverageStrengthScore",
                moving_average_weight,
            ),
            (
                "SupportResistanceStrengthScore",
                support_resistance_weight,
            ),
            (
                "IchimokuStrengthScore",
                ichimoku_weight,
            ),
        )

        for feature_name, weight in candidate_groups:
            try:
                self._get_feature(
                    df,
                    feature_name,
                )

            except ValueError:
                continue

            groups.append(
                (
                    (feature_name,),
                    weight,
                )
            )

        ###########################################################################
        # No family available
        ###########################################################################

        if not groups:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        ###########################################################################
        # Weighted bounded composite
        ###########################################################################

        return self._weighted_generated_features(
            df,
            groups=groups,
            minimum_components=1,
        )

    ###############################################################################
    # Sector Return Leadership
    ###############################################################################

    def _sector_return_leadership_score(
        self,
        df: pd.DataFrame,
        *,
        return_sources: Sequence[str],
        momentum_sources: Sequence[str],
    ) -> pd.Series:
        """
        Aggregate sector-relative return and momentum ranks.

        Output
        ------
        [0, 1]

        Larger values indicate stronger leadership relative to sector peers.
        """

        rank_names: list[str] = []

        rank_names.extend(
            self._cross_sectional_name(
                source,
                "SectorRank",
            )
            for source in return_sources
        )

        rank_names.extend(
            self._cross_sectional_name(
                source,
                "SectorRank",
            )
            for source in momentum_sources
        )

        if not rank_names:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        return self._mean_generated_features(
            df,
            rank_names,
            minimum_components=self._config.minimum_sector_composite_components,
        )

    ###############################################################################
    # Sector Technical Leadership
    ###############################################################################

    def _sector_technical_leadership_score(
        self,
        df: pd.DataFrame,
        *,
        technical_sources: Sequence[str],
    ) -> pd.Series:
        """
        Aggregate sector-relative technical ranks.
        """

        if not technical_sources:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        rank_names = [
            self._cross_sectional_name(
                source,
                "SectorRank",
            )
            for source in technical_sources
        ]

        return self._mean_generated_features(
            df,
            rank_names,
            minimum_components=self._config.minimum_sector_composite_components,
        )

    ###############################################################################
    # Overall Sector Leadership
    ###############################################################################

    def _overall_sector_leadership_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Combine return/momentum and technical sector leadership.

        Default weights
        ---------------
        Return / momentum    60%
        Technical            40%
        """

        (
            return_weight,
            technical_weight,
        ) = self._config.sector_leadership_weights

        groups: list[
            tuple[
                Sequence[str],
                float,
            ]
        ] = []

        ###########################################################################
        # Return leadership
        ###########################################################################

        try:
            self._get_feature(
                df,
                "SectorReturnLeadershipScore",
            )

            groups.append(
                (
                    ("SectorReturnLeadershipScore",),
                    return_weight,
                )
            )

        except ValueError:
            pass

        ###########################################################################
        # Technical leadership
        ###########################################################################

        try:
            self._get_feature(
                df,
                "SectorTechnicalLeadershipScore",
            )

            groups.append(
                (
                    ("SectorTechnicalLeadershipScore",),
                    technical_weight,
                )
            )

        except ValueError:
            pass

        ###########################################################################
        # No components available
        ###########################################################################

        if not groups:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        return self._weighted_generated_features(
            df,
            groups=groups,
            minimum_components=1,
        )

    ###############################################################################
    # Iteration 2
    # Return and Momentum
    ###############################################################################

    def _return_momentum_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date return and momentum leadership features.
        """

        ###########################################################################
        # Resolve upstream features
        ###########################################################################

        return_enabled = any((
            self._config.include_return_ranks,
            self._config.include_return_zscores,
            self._config.include_excess_returns,
        ))
        momentum_enabled = any((
            self._config.include_momentum_ranks,
            self._config.include_momentum_zscores,
        ))
        return_source_columns = (
            self._resolve_source_features(
                df, self._config.return_feature_columns,
                context="Cross-sectional return features",
            ) if return_enabled else ()
        )
        momentum_source_columns = (
            self._resolve_source_features(
                df, self._config.momentum_feature_columns,
                context="Cross-sectional momentum features",
            ) if momentum_enabled else ()
        )

        ###########################################################################
        # Return features
        ###########################################################################

        for source_name in return_source_columns:
            self._generate_return_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Momentum features
        ###########################################################################

        for source_name in momentum_source_columns:
            self._generate_momentum_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Return + momentum leadership composite
        ###########################################################################

        rank_names: list[str] = []

        if self._config.include_return_ranks:
            rank_names.extend(self._cross_sectional_name(source_name, "Rank") for source_name in return_source_columns)

        if self._config.include_momentum_ranks:
            rank_names.extend(self._cross_sectional_name(source_name, "Rank") for source_name in momentum_source_columns)

        rank_names = list(self._resolve_generated_features(df, rank_names))

        if rank_names:
            rank_frame = self._get_features(
                df,
                rank_names,
            )

            valid_count = rank_frame.notna().sum(axis=1)

            leadership = rank_frame.mean(
                axis=1,
                skipna=True,
            ).where(valid_count > 0)

            self._add_feature(
                df,
                "ReturnMomentumLeadership",
                leadership,
                normalized=True,
                valid_range=(
                    0.0,
                    1.0,
                ),
            )

        return df

    ###############################################################################
    # Iteration 3
    # Volume, Participation and Liquidity
    ###############################################################################

    def _volume_liquidity_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date volume and liquidity cross-sectional features.

        Volume Features
        ---------------
        For each configured volume source:

            CS_<source>_Rank
            CS_<source>_ZScore


        Liquidity Features
        ------------------
        For each configured liquidity source:

            CS_<source>_LiquidityRank
            CS_<source>_LiquidityZScore
            CS_<source>_LiquidityExcess


        Composite Features
        ------------------
            CS_MarketParticipationScore
            CS_LiquidityQualityScore

        Notes
        -----
        All generated features are inserted through BaseFeatureGenerator's
        _add_feature() mechanism.
        """

        ###########################################################################
        # Resolve source features
        ###########################################################################

        volume_enabled = self._config.include_volume_ranks or self._config.include_volume_zscores
        liquidity_enabled = any((
            self._config.include_liquidity_ranks,
            self._config.include_liquidity_zscores,
            self._config.include_liquidity_excess,
        ))
        volume_source_columns = (
            self._resolve_source_features(
                df, self._config.volume_feature_columns,
                context="Cross-sectional volume features",
            ) if volume_enabled else ()
        )
        liquidity_source_columns = (
            self._resolve_source_features(
                df, self._config.liquidity_feature_columns,
                context="Cross-sectional liquidity features",
            ) if liquidity_enabled else ()
        )

        ###########################################################################
        # Generate volume features
        ###########################################################################

        for source_name in volume_source_columns:
            self._generate_volume_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Generate liquidity features
        ###########################################################################

        for source_name in liquidity_source_columns:
            self._generate_liquidity_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Market participation composite
        ###########################################################################

        if volume_source_columns:
            participation = self._market_participation_score(
                df,
                volume_source_columns,
            )

            self._add_feature(
                df,
                "MarketParticipationScore",
                participation,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # Liquidity quality composite
        ###########################################################################

        if liquidity_source_columns:
            liquidity_quality = self._liquidity_quality_score(
                df,
                liquidity_source_columns,
            )

            self._add_feature(
                df,
                "LiquidityQualityScore",
                liquidity_quality,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 4
    # Volatility and Risk
    ###############################################################################

    def _volatility_risk_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date volatility and risk features.

        Volatility
        ----------
        For each configured volatility source:

            CS_<source>_SafetyRank
            CS_<source>_SafetyZScore
            CS_<source>_SafetyExcess


        Downside Risk
        -------------
        For each configured downside-risk source:

            CS_<source>_SafetyRank
            CS_<source>_SafetyZScore


        Risk-Adjusted Performance
        -------------------------
        For each configured quality source:

            CS_<source>_QualityRank
            CS_<source>_QualityZScore


        Composite
        ---------
            CS_RiskQualityScore


        Important
        ---------
        All generated features use a consistent direction:

            larger value = better relative risk profile
        """

        ###########################################################################
        # Resolve upstream sources
        ###########################################################################

        volatility_sources = (
            self._resolve_source_features(
                df, self._config.volatility_feature_columns,
                context="Cross-sectional volatility features",
            ) if any((self._config.include_volatility_ranks,
                      self._config.include_volatility_zscores,
                      self._config.include_volatility_excess)) else ()
        )
        downside_sources = (
            self._resolve_source_features(
                df, self._config.downside_risk_feature_columns,
                context="Cross-sectional downside-risk features",
            ) if (self._config.include_downside_risk_ranks or
                  self._config.include_downside_risk_zscores) else ()
        )
        risk_adjusted_sources = (
            self._resolve_source_features(
                df, self._config.risk_adjusted_feature_columns,
                context="Cross-sectional risk-adjusted features",
            ) if (self._config.include_risk_adjusted_ranks or
                  self._config.include_risk_adjusted_zscores) else ()
        )

        ###########################################################################
        # Volatility features
        ###########################################################################

        for source_name in volatility_sources:
            self._generate_volatility_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Downside-risk features
        ###########################################################################

        for source_name in downside_sources:
            self._generate_downside_risk_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Risk-adjusted quality
        ###########################################################################

        for source_name in risk_adjusted_sources:
            self._generate_risk_adjusted_features(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Composite risk quality
        ###########################################################################

        has_safety_rank = bool(volatility_sources) or bool(downside_sources)

        has_quality_rank = bool(risk_adjusted_sources)

        if has_safety_rank or has_quality_rank:
            risk_quality = self._risk_quality_score(
                df,
                volatility_sources=volatility_sources,
                downside_sources=downside_sources,
                risk_adjusted_sources=risk_adjusted_sources,
            )

            self._add_feature(
                df,
                "RiskQualityScore",
                risk_quality,
                normalized=True,
                valid_range=(0.0, 1.0),
            )
            
        return df

    ###############################################################################
    # Iteration 5
    # Technical Strength
    ###############################################################################

    def _technical_strength_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date cross-sectional technical-strength features.

        Families
        --------
        1. Trend
        2. Moving averages
        3. Support / resistance
        4. Ichimoku

        Individual Features
        -------------------
        For each configured source:

            CS_<source>_StrengthRank

            CS_<source>_StrengthZScore

        Optionally:

            CS_<source>_StrengthExcess


        Group Features
        --------------
            CS_TrendStrengthScore

            CS_MovingAverageStrengthScore

            CS_SupportResistanceStrengthScore

            CS_IchimokuStrengthScore


        Overall Feature
        ---------------
            CS_TechnicalStrengthScore


        Notes
        -----
        This method does not recalculate technical indicators.

        It consumes features already generated by the single-stock technical
        modules and compares them across the contemporaneous universe.
        """
        if not any((
            self._config.include_technical_ranks,
            self._config.include_technical_zscores,
            self._config.include_technical_excess,
        )):
            return df

        ###########################################################################
        # 1. Trend
        ###########################################################################

        trend_sources = self._generate_technical_group(
            df,
            cache,
            configured_sources=self._config.trend_feature_columns,
            context="Cross-sectional trend features",
            score_name="TrendStrengthScore",
        )

        ###########################################################################
        # 2. Moving averages
        ###########################################################################

        moving_average_sources = self._generate_technical_group(
            df,
            cache,
            configured_sources=self._config.moving_average_feature_columns,
            context="Cross-sectional moving-average features",
            score_name="MovingAverageStrengthScore",
        )

        ###########################################################################
        # 3. Support / resistance
        ###########################################################################

        support_resistance_sources = self._generate_technical_group(
            df,
            cache,
            configured_sources=self._config.support_resistance_feature_columns,
            context="Cross-sectional support/resistance features",
            score_name="SupportResistanceStrengthScore"
        )

        ###########################################################################
        # 4. Ichimoku
        ###########################################################################

        ichimoku_sources = self._generate_technical_group(
            df,
            cache,
            configured_sources=self._config.ichimoku_feature_columns,
            context="Cross-sectional Ichimoku features",
            score_name="IchimokuStrengthScore",
        )

        ###########################################################################
        # Keep variables for future diagnostics / intelligence
        ###########################################################################

        _ = (
            trend_sources,
            moving_average_sources,
            support_resistance_sources,
            ichimoku_sources,
        )

        ###########################################################################
        # 5. Overall technical strength
        ###########################################################################

        technical_strength = self._overall_technical_strength_score(df)

        self._add_feature(
            df,
            "TechnicalStrengthScore",
            technical_strength,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        return df

    ###############################################################################
    # Iteration 6
    # Sector-Relative Features
    ###############################################################################

    def _sector_relative_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date sector-relative features.

        Source Families
        ---------------
        1. Return
        2. Momentum
        3. Technical strength

        Individual Features
        -------------------
        For every configured source:

            CS_<source>_SectorRank

            CS_<source>_SectorZScore

            CS_<source>_SectorExcess


        Composite Features
        ------------------
            CS_SectorReturnLeadershipScore

            CS_SectorTechnicalLeadershipScore

            CS_SectorLeadershipScore


        Notes
        -----
        Stocks are compared only with other stocks belonging to the same sector
        on the same trading date.
        """

        ###########################################################################
        # Sector information unavailable
        ###########################################################################

        if cache.sector is None:
            if self._config.require_sector_column:
                raise ValueError(
                    f"Sector-relative features require {self._config.sector_column!r}."
                )

            return df

        ###########################################################################
        # Resolve upstream sources
        ###########################################################################

        return_sources = (
            self._resolve_source_features(
                df,
                self._config.sector_return_feature_columns,
                context="Sector-relative return features",
            ) if any((self._config.include_return_ranks,
                      self._config.include_return_zscores,
                      self._config.include_excess_returns)) else ()
        )

        momentum_sources = (
            self._resolve_source_features(
                df,
                self._config.sector_momentum_feature_columns,
                context="Sector-relative momentum features",
            ) if (self._config.include_momentum_ranks or
                  self._config.include_momentum_zscores) else ()
        )

        technical_sources = (
            self._resolve_source_features(
                df,
                self._config.sector_technical_feature_columns,
                context="Sector-relative technical features",
            ) if any((self._config.include_technical_ranks,
                      self._config.include_technical_zscores,
                      self._config.include_technical_excess)) else ()
        )

        ###########################################################################
        # Avoid duplicate processing
        #
        # A source feature could theoretically be configured in more than one
        # family. It should only produce one set of SectorRank/ZScore/Excess
        # columns.
        ###########################################################################

        all_sources = tuple(
            dict.fromkeys(return_sources + momentum_sources + technical_sources)
        )

        ###########################################################################
        # Individual sector-relative features
        ###########################################################################

        for source_name in all_sources:
            self._generate_sector_source(
                df,
                cache,
                source_name,
            )

        ###########################################################################
        # Return / momentum leadership
        ###########################################################################

        if (return_sources or momentum_sources):
            score = self._sector_return_leadership_score(
                df,
                return_sources=return_sources,
                momentum_sources=momentum_sources,
            )

            self._add_feature(
                df,
                "SectorReturnLeadershipScore",
                score,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # Technical leadership
        ###########################################################################

        if technical_sources:
            score = self._sector_technical_leadership_score(
                df,
                technical_sources=technical_sources,
            )

            self._add_feature(
                df,
                "SectorTechnicalLeadershipScore",
                score,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # Overall sector leadership
        ###########################################################################

        sector_leadership = self._overall_sector_leadership_score(df)

        if sector_leadership.notna().any():
            self._add_feature(
                df,
                "SectorLeadershipScore",
                sector_leadership,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 7
    # Cross-Sectional Composite Features
    ###############################################################################

    # _____________________________________________________________________________
    # Return Leadership
    # _____________________________________________________________________________

    def _return_leadership_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Combine cross-sectional return ranks across multiple horizons.
        """

        return self._bounded_generated_mean(
            df,
            self._config.return_leadership_columns,
        )

    # _____________________________________________________________________________
    # Momentum Leadership
    # _____________________________________________________________________________

    def _momentum_leadership_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Combine cross-sectional momentum ranks.
        """

        return self._bounded_generated_mean(
            df,
            self._config.momentum_leadership_columns,
        )

    # _____________________________________________________________________________
    # Participation Quality
    # _____________________________________________________________________________

    def _participation_quality_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Combine market participation and relative liquidity quality.
        """

        return self._bounded_generated_mean(
            df,
            self._config.participation_quality_columns,
        )

    # _____________________________________________________________________________
    # Relative Risk Quality
    # _____________________________________________________________________________

    def _relative_risk_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Aggregate available risk-quality components.
        """

        return self._bounded_generated_mean(
            df,
            self._config.relative_risk_columns,
        )

    # _____________________________________________________________________________
    # Relative Technical Quality
    # _____________________________________________________________________________

    def _relative_technical_score(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Aggregate available technical-strength components.
        """

        return self._bounded_generated_mean(
            df,
            self._config.relative_technical_columns,
        )

    # _____________________________________________________________________________
    # Sector Leadership Composite
    # _____________________________________________________________________________

    def _sector_leadership_composite(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Aggregate sector-relative leadership dimensions.
        """

        return self._bounded_generated_mean(
            df,
            self._config.sector_leadership_columns,
        )

    # _____________________________________________________________________________
    # Weighted Opportunity Dimension Composite
    # _____________________________________________________________________________

    def _weighted_dimension_score(
        self,
        df: pd.DataFrame,
        *,
        dimension_names: Sequence[str],
        weights: Sequence[float],
        minimum_dimensions: int,
    ) -> pd.Series:
        """
        Combine generated bounded dimensions with row-wise weight renormalization.

        Parameters
        ----------
        dimension_names
            Logical generated-feature names.

        weights
            Weights aligned with dimension_names.

        minimum_dimensions
            Minimum valid dimensions required for a result.
        """

        if len(dimension_names) != len(weights):
            raise ValueError("dimension_names and weights must have equal length.")

        weighted_sum = pd.Series(
            0.0,
            index=df.index,
            dtype=np.float64,
        )

        available_weight = pd.Series(
            0.0,
            index=df.index,
            dtype=np.float64,
        )

        valid_dimension_count = pd.Series(
            0,
            index=df.index,
            dtype=np.int16,
        )

        for name, weight in zip(
            dimension_names,
            weights,
            strict=True,
        ):
            if weight <= 0:
                continue

            try:
                values = self._get_feature(
                    df,
                    name,
                )

            except ValueError:
                continue

            values = self._to_numeric(values).clip(
                0.0,
                1.0,
            )

            valid = values.notna()

            weighted_sum = weighted_sum + values.fillna(0.0) * float(weight)

            available_weight = available_weight + valid.astype(np.float64) * float(
                weight
            )

            valid_dimension_count = valid_dimension_count + valid.astype(np.int16)

        score = weighted_sum / available_weight.replace(
            0.0,
            np.nan,
        )

        score = score.where(valid_dimension_count >= minimum_dimensions)

        return score.clip(
            0.0,
            1.0,
        )

    # _____________________________________________________________________________
    # Feature generator
    # _____________________________________________________________________________

    def _composite_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate high-level cross-sectional opportunity composites.

        Produced Features
        -----------------
        CS_ReturnLeadershipScore

        CS_MomentumLeadershipScore

        CS_ParticipationQualityScore

        CS_RelativeRiskScore

        CS_RelativeTechnicalScore

        CS_SectorLeadershipComposite

        CS_CrossSectionalOpportunityScore

        CS_OpportunityConfirmationScore

        CS_RiskAdjustedOpportunityScore


        Notes
        -----
        These features summarize upstream cross-sectional information.

        They are intended as additional model features, not replacements for the
        detailed rank, z-score, excess, safety and sector-relative inputs.
        """

        del cache

        ###########################################################################
        # 1. Return leadership
        ###########################################################################

        score = self._return_leadership_score(df)

        self._add_feature(
            df,
            "ReturnLeadershipScore",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Momentum leadership
        ###########################################################################

        score = self._momentum_leadership_score(df)

        self._add_feature(
            df,
            "MomentumLeadershipScore",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 3. Participation quality
        ###########################################################################

        score = self._participation_quality_score(df)

        self._add_feature(
            df,
            "ParticipationQualityScore",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 4. Relative risk quality
        ###########################################################################

        score = self._relative_risk_score(df)

        self._add_feature(
            df,
            "RelativeRiskScore",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Relative technical quality
        ###########################################################################

        score = self._relative_technical_score(df)

        self._add_feature(
            df,
            "RelativeTechnicalScore",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Sector leadership
        ###########################################################################

        score = self._sector_leadership_composite(df)

        self._add_feature(
            df,
            "SectorLeadershipComposite",
            score,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 7. Overall opportunity
        ###########################################################################

        opportunity_name = "CrossSectionalOpportunityScore"

        dimension_names = (
            "ReturnLeadershipScore",
            "MomentumLeadershipScore",
            "ParticipationQualityScore",
            "RelativeRiskScore",
            "RelativeTechnicalScore",
            "SectorLeadershipComposite",
        )

        opportunity = self._weighted_dimension_score(
            df,
            dimension_names=dimension_names,
            weights=self._config.opportunity_weights,
            minimum_dimensions=self._config.minimum_opportunity_dimensions,
        )

        self._add_feature(
            df,
            opportunity_name,
            opportunity,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 8. Participation-confirmed opportunity
        ###########################################################################

        try:
            opportunity = self._get_feature(
                df,
                opportunity_name,
            )

            participation = self._get_feature(
                df,
                "ParticipationQualityScore",
            )

        except ValueError:
            opportunity = None
            participation = None

        if opportunity is not None and participation is not None:
            opportunity = self._to_numeric(opportunity).clip(0.0, 1.0)

            participation = self._to_numeric(participation).clip(0.0, 1.0)

            floor = float(self._config.participation_confirmation_floor)

            confirmation_multiplier = floor + (1.0 - floor) * participation

            confirmed = opportunity * confirmation_multiplier

            self._add_feature(
                df,
                "OpportunityConfirmationScore",
                confirmed,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # 9. Risk-adjusted opportunity
        ###########################################################################

        try:
            opportunity = self._get_feature(
                df,
                opportunity_name,
            )

            risk_quality = self._get_feature(
                df,
                "RelativeRiskScore",
            )

        except ValueError:
            opportunity = None
            risk_quality = None

        if opportunity is not None and risk_quality is not None:
            opportunity = self._to_numeric(opportunity).clip(0.0, 1.0)

            risk_quality = self._to_numeric(risk_quality).clip(0.0, 1.0)

            penalty_strength = float(self._config.risk_penalty_strength)

            risk_multiplier = 1.0 - penalty_strength * (1.0 - risk_quality)

            adjusted = opportunity * risk_multiplier

            self._add_feature(
                df,
                "RiskAdjustedOpportunityScore",
                adjusted,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 8
    # Cross-Sectional Intelligence
    ###############################################################################

    # _____________________________________________________________________________
    # Intelligence Dimension Resolution
    # _____________________________________________________________________________

    def _resolve_intelligence_dimensions(
        self,
        df: pd.DataFrame,
    ) -> tuple[str, ...]:
        """
        Return available Iteration-7 dimensions.

        Availability is checked through BaseFeatureGenerator._get_feature(), so
        features may still be buffered in the current transformation.
        """

        resolved: list[str] = []

        for name in self._config.intelligence_dimension_columns:
            try:
                self._get_feature(
                    df,
                    name,
                )

            except ValueError:
                continue

            resolved.append(name)

        return tuple(resolved)

    # _____________________________________________________________________________
    # Intelligence Dimension Frame
    # _____________________________________________________________________________

    def _intelligence_dimension_frame(
        self,
        df: pd.DataFrame,
        names: Sequence[str],
    ) -> pd.DataFrame:
        """
        Retrieve bounded cross-sectional opportunity dimensions.
        """

        resolved = self._resolve_generated_features(df, names)

        if not resolved:
            return pd.DataFrame(
                index=df.index,
            )

        values = pd.DataFrame(
            {
                name: self._get_feature(df, name)
                for name in resolved
            },
            index=df.index,
        )

        return (
            values.replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

    # _____________________________________________________________________________
    # Dimension Agreement
    # _____________________________________________________________________________

    def _dimension_agreement(
        self,
        values: pd.DataFrame,
    ) -> pd.Series:
        """
        Measure agreement among high-level cross-sectional dimensions.

        Calculation
        -----------
            agreement = 1 - 2 * std(dimensions)

        Since components lie in [0, 1], dispersion near zero gives agreement
        near one.

        Output
        ------
        [0, 1]
        """

        if values.empty:
            return pd.Series(
                np.nan,
                index=values.index,
                dtype=np.float64,
            )

        valid_count = values.notna().sum(axis=1)

        dispersion = values.std(
            axis=1,
            skipna=True,
            ddof=0,
        )

        agreement = 1.0 - 2.0 * dispersion

        agreement = agreement.where(
            valid_count >= self._config.minimum_intelligence_dimensions
        )

        return agreement.clip(
            0.0,
            1.0,
        )

    # _____________________________________________________________________________
    # Leadership Breadth
    # _____________________________________________________________________________

    def _leadership_breadth(
        self,
        values: pd.DataFrame,
    ) -> pd.Series:
        """
        Fraction of valid dimensions exceeding leadership_threshold.

        Output
        ------
        [0, 1]
        """

        if values.empty:
            return pd.Series(
                np.nan,
                index=values.index,
                dtype=np.float64,
            )

        valid = values.notna()

        valid_count = valid.sum(axis=1)

        leadership_count = ((values >= self._config.leadership_threshold) & valid).sum(
            axis=1
        )

        breadth = leadership_count / valid_count.replace(
            0,
            np.nan,
        )

        breadth = breadth.where(
            valid_count >= self._config.minimum_intelligence_dimensions
        )

        return breadth.clip(
            0.0,
            1.0,
        )

    # _____________________________________________________________________________
    # Opportunity Balance
    # _____________________________________________________________________________

    def _opportunity_balance(
        self,
        values: pd.DataFrame,
        agreement: pd.Series,
    ) -> pd.Series:
        """
        Measure whether opportunity is simultaneously strong and balanced.

        Uses geometric mean:

            sqrt(mean_strength * agreement)

        Output
        ------
        [0, 1]
        """

        valid_count = values.notna().sum(axis=1)

        mean_strength = values.mean(
            axis=1,
            skipna=True,
        )

        balance = pd.Series(np.sqrt(
            mean_strength.clip(
                0.0,
                1.0,
            )
            * agreement.clip(
                0.0,
                1.0,
            )
        ))

        balance = balance.where(
            valid_count >= self._config.minimum_intelligence_dimensions
        )

        return balance.clip(
            0.0,
            1.0,
        )

    # _____________________________________________________________________________
    # Symbol-Time Ordering
    # _____________________________________________________________________________

    def _symbol_time_order(
        self,
        df: pd.DataFrame,
    ) -> pd.Index:
        """
        Return row indices sorted by Symbol and Date.

        Stable ordering ensures deterministic temporal calculations.
        """

        return df.sort_values(
            [
                self._config.symbol_column,
                self._config.date_column,
            ],
            kind="stable",
        ).index

    # _____________________________________________________________________________
    # Symbol Difference
    # _____________________________________________________________________________

    def _symbol_difference(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        periods: int,
    ) -> pd.Series:
        """
        Difference in a cross-sectional feature over previous symbol observations.

        Positive value:
            relative leadership improved.

        Negative value:
            relative leadership deteriorated.
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                "__symbol__": df.loc[
                    ordered_index,
                    self._config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        difference = ordered.groupby(
            "__symbol__",
            sort=False,
            observed=True,
        )["__value__"].diff(periods)

        return difference.reindex(df.index)

    # _____________________________________________________________________________
    # Rank Stability
    # _____________________________________________________________________________

    def _symbol_rolling_stability(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        window: int,
    ) -> pd.Series:
        """
        Rolling stability of cross-sectional leadership.

        Calculation
        -----------
            stability = 1 - rolling_std / 0.5

        Output
        ------
        [0, 1]

        Higher values indicate more stable relative leadership.
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                "__symbol__": df.loc[
                    ordered_index,
                    self._config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        minimum_periods = max(
            2,
            int(np.ceil(window * self._config.rolling_min_fraction)),
        )

        rolling_std = (
            ordered.groupby(
                "__symbol__",
                sort=False,
                observed=True,
            )["__value__"]
            .rolling(
                window=window,
                min_periods=minimum_periods,
            )
            .std(ddof=0)
            .reset_index(
                level=0,
                drop=True,
            )
        )

        stability = 1.0 - rolling_std / 0.5

        return stability.clip(
            0.0,
            1.0,
        ).reindex(df.index)

    # _____________________________________________________________________________
    # Relative Leadership Acceleration
    # _____________________________________________________________________________

    def _symbol_relative_acceleration(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        short_window: int,
        long_window: int,
    ) -> pd.Series:
        """
        Compare short-term relative leadership with its longer baseline.

        Calculation
        -----------
            short rolling mean - long rolling mean

        Positive:
            relative leadership is accelerating.

        Negative:
            relative leadership is weakening.

        Output
        ------
        [-1, 1]
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                "__symbol__": df.loc[
                    ordered_index,
                    self._config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        grouped = ordered.groupby(
            "__symbol__",
            sort=False,
            observed=True,
        )["__value__"]

        short_min_periods = max(
            1,
            int(np.ceil(short_window * self._config.rolling_min_fraction)),
        )

        long_min_periods = max(
            2,
            int(np.ceil(long_window * self._config.rolling_min_fraction)),
        )

        short_mean = (
            grouped.rolling(
                window=short_window,
                min_periods=short_min_periods,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
        )

        long_mean = (
            grouped.rolling(
                window=long_window,
                min_periods=long_min_periods,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
        )

        acceleration = short_mean - long_mean

        return acceleration.clip(
            -1.0,
            1.0,
        ).reindex(df.index)

    # _____________________________________________________________________________
    # Iteration 8: Feature generator
    # _____________________________________________________________________________

    def _cross_sectional_intelligence(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate high-level cross-sectional intelligence features.

        Contemporaneous Features
        ------------------------
        CS_DimensionAgreement

        CS_LeadershipBreadth

        CS_OpportunityBalance

        CS_MarketLeaderFlag

        CS_OpportunityRank

        CS_OpportunityZScore


        Temporal Features
        -----------------
        CS_OpportunityRankMomentum_<window>

        CS_OpportunityRankStability_<window>

        CS_OpportunityAcceleration_<short>_<long>


        Notes
        -----
        Same-date rank and z-score calculations use only contemporaneous stocks.

        Temporal features operate independently per symbol using only current and
        historical observations.
        """

        ###########################################################################
        # Resolve Iteration-7 dimensions
        ###########################################################################

        dimension_names = self._resolve_intelligence_dimensions(df)

        dimension_values = self._intelligence_dimension_frame(
            df,
            dimension_names,
        )

        ###########################################################################
        # 1. Dimension agreement
        ###########################################################################

        agreement = self._dimension_agreement(dimension_values)

        self._add_feature(
            df,
            "DimensionAgreement",
            agreement,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 2. Leadership breadth
        ###########################################################################

        breadth = self._leadership_breadth(dimension_values)

        self._add_feature(
            df,
            "LeadershipBreadth",
            breadth,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 3. Opportunity balance
        ###########################################################################

        balance = self._opportunity_balance(
            dimension_values,
            agreement,
        )

        self._add_feature(
            df,
            "OpportunityBalance",
            balance,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Retrieve main opportunity source
        ###########################################################################

        try:
            opportunity = self._get_feature(
                df,
                self._config.opportunity_source_column,
            )

        except ValueError:
            if self._config.strict_source_columns:
                raise ValueError(
                    "Cross-sectional intelligence requires "
                    f"{self._config.opportunity_source_column!r}."
                )

            return df

        opportunity = self._to_numeric(opportunity).clip(
            0.0,
            1.0,
        )

        ###########################################################################
        # 4. Same-date final opportunity rank
        ###########################################################################

        opportunity_rank = self._percentile_rank(
            opportunity,
            cache,
            ascending=True,
        )

        self._add_feature(
            df,
            "OpportunityRank",
            opportunity_rank,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 5. Same-date final opportunity z-score
        ###########################################################################

        opportunity_zscore = self._zscore(
            opportunity,
            cache,
        )

        self._add_feature(
            df,
            "OpportunityZScore",
            opportunity_zscore,
        )

        ###########################################################################
        # 6. Market-leader flag
        #
        # Use explicit percentile rank when available. This is preferable to
        # thresholding the raw composite because the meaning becomes purely
        # cross-sectional.
        ###########################################################################

        valid = opportunity_rank.notna()

        leader_flag = opportunity_rank >= self._config.market_leader_threshold

        leader_values = leader_flag.astype(np.float64).where(valid, 0.0)

        self._add_feature(
            df,
            "MarketLeaderFlag",
            leader_values,
            dtype=self.int_dtype,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # Temporal intelligence source
        #
        # Prefer opportunity percentile rank because this makes historical
        # comparisons insensitive to changing composite-score distributions.
        ###########################################################################

        temporal_source = opportunity_rank

        ###########################################################################
        # 7. Rank momentum
        ###########################################################################

        for window in self._config.rank_momentum_windows:
            momentum = self._symbol_difference(
                df,
                temporal_source,
                periods=window,
            )

            self._add_feature(
                df,
                f"OpportunityRankMomentum_{window}",
                momentum,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

        ###########################################################################
        # 8. Rank stability
        ###########################################################################

        for window in self._config.rank_stability_windows:
            stability = self._symbol_rolling_stability(
                df,
                temporal_source,
                window=window,
            )

            self._add_feature(
                df,
                f"OpportunityRankStability_{window}",
                stability,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

        ###########################################################################
        # 9. Relative acceleration
        ###########################################################################

        for (
            short_window,
            long_window,
        ) in self._config.relative_acceleration_windows:
            acceleration = self._symbol_relative_acceleration(
                df,
                temporal_source,
                short_window=short_window,
                long_window=long_window,
            )

            self._add_feature(
                df,
                f"OpportunityAcceleration_{short_window}_{long_window}",
                acceleration,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )
            
        return df
