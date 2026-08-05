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

from dataclasses import dataclass, fields
from typing import Literal, Sequence

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN, VALUE

from .base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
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
    "dense",
]

RankDirection = Literal[
    "ascending",
    "descending",
]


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

    copy: bool = True

    fillna: bool = False

    dtype: str = "float32"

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

    ###############################################################################
    # Iteration 2: Return and momentum sources
    ###############################################################################

    return_feature_columns: tuple[str, ...] = (
        "ROC_3",
        "ROC_5",
    )

    momentum_feature_columns: tuple[str, ...] = (
        "RSI_5",
        "RSI_7",
        "MOM_5",
        "MOM_10",
        "STOCH_K_14",
    )

    ###############################################################################
    # Generated representations
    ###############################################################################

    include_return_ranks: bool = True

    include_return_zscores: bool = True

    include_excess_returns: bool = True

    include_momentum_ranks: bool = True

    include_momentum_zscores: bool = True

    ###############################################################################
    # Source-column behavior
    ###############################################################################

    strict_source_columns: bool = True

    feature_prefix: str = "CS"

    ###############################################################################
    # Iteration 3: Volume and liquidity sources
    ###############################################################################

    volume_feature_columns: tuple[str, ...] = (
        "RelativeVolume20",
        "VolumeZScore20",
        "VolumeCompositeScore",
    )

    liquidity_feature_columns: tuple[str, ...] = (VALUE,)

    ###############################################################################
    # Ranking direction
    ###############################################################################

    descending_liquidity_features: tuple[str, ...] = ()

    ###############################################################################
    # Generated representations
    ###############################################################################

    include_volume_ranks: bool = True

    include_volume_zscores: bool = True

    include_liquidity_ranks: bool = True

    include_liquidity_zscores: bool = True

    include_liquidity_excess: bool = True

    ###############################################################################
    # Iteration 4: Volatility and risk sources
    ###############################################################################

    volatility_feature_columns: tuple[str, ...] = (
        "ATRRatio14",
        "HistoricalVolatility20",
    )

    downside_risk_feature_columns: tuple[str, ...] = (
        "ST20_VaR95",
        "ST20_CVaR95",
    )

    risk_adjusted_feature_columns: tuple[str, ...] = ("ST20_EfficiencyRatio",)

    ###############################################################################
    # Generated representations
    ###############################################################################

    include_volatility_ranks: bool = True

    include_volatility_zscores: bool = True

    include_volatility_excess: bool = True

    include_downside_risk_ranks: bool = True

    include_downside_risk_zscores: bool = True

    include_risk_adjusted_ranks: bool = True

    include_risk_adjusted_zscores: bool = True

    include_cross_sectional_risk_score: bool = True

    ###############################################################################
    # Ranking polarity
    ###############################################################################

    lower_is_better_risk_features: tuple[str, ...] = (
        "ATRRatio14",
        "HistoricalVolatility20",
    )

    ###############################################################################
    # Iteration 5: Technical-strength sources
    ###############################################################################

    trend_feature_columns: tuple[str, ...] = (
        "TrendAlignment",
        "TrendConsistency",
        "TrendAcceleration",
    )

    moving_average_feature_columns: tuple[str, ...] = (
        "EMAAlignmentScore",
        "TrendExpansion",
        "MovingAverageCompositeScore",
    )

    support_resistance_feature_columns: tuple[str, ...] = (
        "SRTrendBias",
        "SRBreakoutPressure",
        "SRCompositeScore",
    )

    ichimoku_feature_columns: tuple[str, ...] = (
        "TKCrossStrength",
        "PriceCloudStrength",
        "IchimokuCompositeStrength",
    )

    ###############################################################################
    # Generated representations
    ###############################################################################

    include_technical_ranks: bool = True

    include_technical_zscores: bool = True

    include_technical_excess: bool = False

    include_group_scores: bool = True

    include_technical_strength_score: bool = True

    ###############################################################################
    # Technical polarity
    ###############################################################################

    lower_is_better_technical_features: tuple[str, ...] = ()

    ###############################################################################
    # Composite weighting
    ###############################################################################

    technical_group_weights: tuple[float, float, float, float] = (
        0.30,  # Trend
        0.20,  # Moving averages
        0.20,  # Support/resistance
        0.30,  # Ichimoku
    )

    minimum_group_components: int = 1

    ###############################################################################
    # Iteration 7: Cross-sectional composite features
    ###############################################################################

    include_return_leadership_score: bool = True

    include_momentum_leadership_score: bool = True

    include_participation_quality_score: bool = True

    include_relative_risk_score: bool = True

    include_relative_technical_score: bool = True

    include_sector_leadership_score: bool = True

    include_cross_sectional_opportunity_score: bool = True

    ###############################################################################
    # Composite component columns
    ###############################################################################

    return_rank_columns: tuple[str, ...] = (
        "CS_ROC_3_Rank",
        "CS_ROC_5_Rank",
    )

    momentum_rank_columns: tuple[str, ...] = (
        "CS_RSI_5_Rank",
        "CS_RSI_7_Rank",
        "CS_MOM_5_Rank",
        "CS_MOM_10_Rank",
        "CS_STOCH_K_14_Rank",
    )

    participation_component_columns: tuple[str, ...] = (
        "CS_MarketParticipationScore",
        "CS_RelativeVolume20_Rank",
        "CS_Value_Rank",
    )

    risk_component_columns: tuple[str, ...] = (
        "CS_RiskQualityScore",
        "CS_HistoricalVolatility20_SafetyRank",
        "CS_ST20_CVaR95_SafetyRank",
        "CS_ST20_EfficiencyRatio_QualityRank",
    )

    technical_component_columns: tuple[str, ...] = (
        "CS_TechnicalStrengthScore",
        "CS_TrendStrengthScore",
        "CS_MovingAverageStrengthScore",
        "CS_SupportResistanceStrengthScore",
        "CS_IchimokuStrengthScore",
    )

    sector_component_columns: tuple[str, ...] = (
        "CS_SectorReturnLeadershipScore",
        "CS_SectorTechnicalLeadershipScore",
    )

    ###############################################################################
    # Composite requirements
    ###############################################################################

    minimum_composite_components: int = 1

    minimum_opportunity_dimensions: int = 3

    ###############################################################################
    # Opportunity-score weights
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
    # Iteration 8: Cross-sectional intelligence
    ###############################################################################

    include_dimension_agreement: bool = True

    include_leadership_breadth: bool = True

    include_opportunity_balance: bool = True

    include_market_leader_flag: bool = True

    include_opportunity_rank: bool = True

    include_opportunity_zscore: bool = True

    include_rank_momentum: bool = True

    include_rank_stability: bool = True

    include_relative_acceleration: bool = True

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
    # Temporal intelligence
    ###############################################################################

    rank_momentum_windows: tuple[int, ...] = (
        1,
        5,
        10,
    )

    rank_stability_windows: tuple[int, ...] = (
        5,
        20,
    )

    relative_acceleration_windows: tuple[tuple[int, int], ...] = ((5, 20),)

    ###############################################################################
    # Temporal source
    ###############################################################################

    opportunity_source_column: str = "CS_CrossSectionalOpportunityScore"

    ###########################################################################
    # Validation/output behavior
    ###########################################################################

    require_sector_column: bool = False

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

        if prefix != "CS":
            prefix_derived_fields = (
                "return_rank_columns",
                "momentum_rank_columns",
                "participation_component_columns",
                "risk_component_columns",
                "technical_component_columns",
                "sector_component_columns",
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

        for name in (
            "minimum_symbols",
            "minimum_sector_symbols",
            "minimum_group_components",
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
            if (
                getattr(self, f"include_{name.removesuffix('_windows')}")
                and not configured
            ):
                raise ValueError(f"{name} cannot be empty when enabled.")

        acceleration_windows = self.relative_acceleration_windows
        if not isinstance(acceleration_windows, tuple):
            raise TypeError("relative_acceleration_windows must be a tuple of pairs.")
        if self.include_relative_acceleration and not acceleration_windows:
            raise ValueError(
                "relative_acceleration_windows cannot be empty when enabled."
            )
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

        unknown_polarity_columns = (
            set(self.lower_is_better_risk_features) - all_risk_columns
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

        unknown_polarity_columns = (
            set(self.lower_is_better_technical_features) - all_technical_columns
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

        if self.minimum_group_components < 1:
            raise ValueError("minimum_group_components must be at least 1.")

        ###############################################################################
        # Iteration 7 validation
        ###############################################################################

        composite_column_groups = {
            "return_rank_columns": self.return_rank_columns,
            "momentum_rank_columns": self.momentum_rank_columns,
            "participation_component_columns": self.participation_component_columns,
            "risk_component_columns": self.risk_component_columns,
            "technical_component_columns": self.technical_component_columns,
            "sector_component_columns": self.sector_component_columns,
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
    Cached panel metadata reused by all cross-sectional feature groups.

    Attributes
    ----------
    date
        Date values aligned with input rows.

    symbol
        Symbol values aligned with input rows.

    sector
        Optional sector values aligned with input rows.

    date_groups
        Pandas GroupBy object defining one cross-sectional universe per date.

    eligible_count
        Number of distinct symbols observed on each date.

    eligible_row_mask
        Row-level mask identifying dates with at least ``minimum_symbols``.

    dates
        Unique trading dates in their observed order.

    symbols
        Unique symbols in their observed order.
    """

    date: pd.Series

    symbol: pd.Series

    sector: pd.Series | None

    date_groups: pd.core.groupby.generic.DataFrameGroupBy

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
        self.config = resolve_feature_config(config, CrossSectionalConfig)
        super().__init__(
            FeatureMetadata(
                name="CrossSectionalFeatures",
                category="cross_sectional",
                description="Universe-level cross-sectional feature generator.",
                feature_prefix=self.config.feature_prefix,
                tags=("cross_sectional", "ranking", "universe"),
            ),
            configuration=self.config,
        )
        self._internal_columns: list[str] = []

    ###########################################################################
    # Public API
    ###########################################################################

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

        Returns
        -------
        pd.DataFrame
            Input data plus generated cross-sectional features.
        """

        if not self.enabled:
            return self.disabled_frame(df)

        self.generated_features.clear()
        source_columns = tuple(df.columns)

        self._validate(df)
        self._reject_feature_collisions(df)

        data = self.prepare_frame(df, context)

        cache = self._build_cache(data)

        #######################################################################
        # Future iterations
        #######################################################################

        data = self._return_momentum_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._volume_liquidity_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._volatility_risk_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._technical_strength_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._sector_relative_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._composite_features(data, cache)
        data = self.flush_feature_batch(data, continue_batch=True)
        data = self._cross_sectional_intelligence(data, cache)

        if self.config.fillna:
            data = self._sanitize(
                data,
                self.generated_features,
            )

        return self.finalize_frame(data, source_columns)

    ###########################################################################
    # Validation
    ###########################################################################

    def _validate(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Validate the long-format market panel.
        """

        self._validate_frame_contract(df)

        if df.empty:
            raise ValueError("Cross-sectional input DataFrame cannot be empty.")

        required = {
            self.config.date_column,
            self.config.symbol_column,
        }

        if self.config.require_sector_column:
            required.add(self.config.sector_column)

        missing = sorted(column for column in required if column not in df.columns)

        if missing:
            raise KeyError(f"Missing required cross-sectional columns: {missing}.")

        date_column = self.config.date_column
        symbol_column = self.config.symbol_column

        if not pd.api.types.is_datetime64_any_dtype(df[date_column].dtype):
            raise TypeError(
                f"Date column {date_column!r} must use a pandas datetime64 dtype."
            )

        if df[date_column].isna().any():
            count = int(df[date_column].isna().sum())

            raise ValueError(
                f"Date column {date_column!r} contains {count} missing values."
            )

        normalized_dates = df[date_column].dt.normalize()
        if not normalized_dates.equals(df[date_column]):
            raise ValueError(
                f"Date column {date_column!r} must contain normalized daily dates "
                "without time-of-day values."
            )

        if df[symbol_column].isna().any():
            count = int(df[symbol_column].isna().sum())

            raise ValueError(
                f"Symbol column {symbol_column!r} contains {count} missing values."
            )

        symbol_as_string = df[symbol_column].astype("string")

        empty_symbols = symbol_as_string.str.strip().eq("")

        if empty_symbols.any():
            raise ValueError("Symbol column contains empty symbol identifiers.")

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
                f"Each date-symbol pair must be unique. Duplicate examples: {examples}"
            )

        symbol_counts = df.groupby(
            date_column,
            sort=False,
            observed=True,
        )[symbol_column].nunique()

        if symbol_counts.empty:
            raise ValueError("No valid trading-date groups were found.")

        maximum_symbols = int(symbol_counts.max())

        if maximum_symbols < self.config.minimum_symbols:
            raise ValueError(
                "No trading date contains enough symbols for reliable "
                "cross-sectional calculations. "
                f"Required={self.config.minimum_symbols}, "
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
        Build reusable universe metadata.
        """

        date_column = self.config.date_column
        symbol_column = self.config.symbol_column

        date = df[date_column]
        symbol = df[symbol_column]

        sector: pd.Series | None = None

        if self.config.sector_column in df.columns:
            sector = df[self.config.sector_column]

        date_groups = df.groupby(
            date_column,
            sort=False,
            observed=True,
            group_keys=False,
        )

        eligible_count = date_groups[symbol_column].nunique().astype(np.int32)

        eligible_dates = eligible_count.index[
            eligible_count >= self.config.minimum_symbols
        ]

        eligible_row_mask = date.isin(eligible_dates).astype(bool)

        return CrossSectionalCache(
            date=date,
            symbol=symbol,
            sector=sector,
            date_groups=date_groups,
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

    @staticmethod
    def _require_columns(
        df: pd.DataFrame,
        columns: Sequence[str],
        *,
        context: str,
    ) -> None:
        """
        Require source columns for a cross-sectional feature group.
        """

        missing = [column for column in columns if column not in df.columns]

        if missing:
            raise KeyError(f"{context} requires missing source columns: {missing}.")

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

        required_valid_count = np.ceil(
            universe_count.astype(np.float64) * self.config.minimum_valid_fraction
        )

        return cache.eligible_row_mask & (valid_count >= required_valid_count)

    ###########################################################################
    # Cross-Sectional Percentile Rank
    ###########################################################################

    def _percentile_rank(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        *,
        ascending: bool = True,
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

        valid_group = self._valid_group_mask(
            numeric,
            cache,
        )

        ordinal_rank = numeric.groupby(
            cache.date,
            sort=False,
            observed=True,
        ).rank(
            method=self.config.rank_method,
            ascending=ascending,
            na_option="keep",
        )

        ranked_group = ordinal_rank.groupby(
            cache.date,
            sort=False,
            observed=True,
        )
        minimum_rank = ranked_group.transform("min")
        rank_span = ranked_group.transform("max") - minimum_rank
        ranked = (ordinal_rank - minimum_rank) / rank_span
        ranked = ranked.mask(
            ordinal_rank.notna() & rank_span.le(EPS),
            0.5,
        )

        ranked = ranked.where(valid_group)

        return ranked.astype(self.config.dtype)

    ###########################################################################
    # Centered Percentile Rank
    ###########################################################################

    def _centered_rank(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        *,
        ascending: bool = True,
    ) -> pd.Series:
        """
        Convert percentile rank from [0, 1] to [-1, 1].
        """

        percentile = self._percentile_rank(
            values,
            cache,
            ascending=ascending,
        )

        return (2.0 * percentile - 1.0).astype(self.config.dtype)

    ###########################################################################
    # Standard Cross-Sectional Z-Score
    ###########################################################################

    def _standard_zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Calculate mean/std z-scores independently for each trading date.
        """

        numeric = self._to_numeric(values)

        valid_group = self._valid_group_mask(
            numeric,
            cache,
        )

        grouped = numeric.groupby(
            cache.date,
            sort=False,
            observed=True,
        )

        mean = grouped.transform("mean")

        std = grouped.transform("std")

        zscore = (numeric - mean) / (std + EPS)

        zscore = zscore.where(std > EPS)

        zscore = zscore.where(valid_group)

        if self.config.zscore_clip is not None:
            zscore = zscore.clip(
                -self.config.zscore_clip,
                self.config.zscore_clip,
            )

        return zscore.astype(self.config.dtype)

    ###########################################################################
    # Robust Cross-Sectional Z-Score
    ###########################################################################

    def _robust_zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Calculate median/MAD-based cross-sectional z-scores.

        The factor 1.4826 makes MAD approximately comparable to standard
        deviation for normally distributed values.
        """

        numeric = self._to_numeric(values)

        valid_group = self._valid_group_mask(
            numeric,
            cache,
        )

        grouped = numeric.groupby(
            cache.date,
            sort=False,
            observed=True,
        )

        median = grouped.transform("median")

        absolute_deviation = (numeric - median).abs()

        mad = absolute_deviation.groupby(
            cache.date,
            sort=False,
            observed=True,
        ).transform("median")

        robust_scale = 1.4826 * mad

        zscore = (numeric - median) / (robust_scale + EPS)

        zscore = zscore.where(robust_scale > EPS)

        zscore = zscore.where(valid_group)

        if self.config.zscore_clip is not None:
            zscore = zscore.clip(
                -self.config.zscore_clip,
                self.config.zscore_clip,
            )

        return zscore.astype(self.config.dtype)

    ###########################################################################
    # Configured Cross-Sectional Z-Score
    ###########################################################################

    def _zscore(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Calculate the configured date-local z-score.
        """

        if self.config.robust_zscore:
            return self._robust_zscore(
                values,
                cache,
            )

        return self._standard_zscore(
            values,
            cache,
        )

    ###########################################################################
    # Cross-Sectional Demeaning
    ###########################################################################

    def _demean(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """
        Subtract the same-date universe mean from each observation.
        """

        numeric = self._to_numeric(values)

        valid_group = self._valid_group_mask(
            numeric,
            cache,
        )

        group_mean = numeric.groupby(
            cache.date,
            sort=False,
            observed=True,
        ).transform("mean")

        result = (numeric - group_mean).where(valid_group)

        return result.astype(self.config.dtype)

    ###########################################################################
    # Sector-Relative Demeaning
    ###########################################################################

    def _sector_demean(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
        *,
        minimum_sector_symbols: int | None = None,
    ) -> pd.Series:
        """
        Subtract the date-sector mean from each observation.

        This utility is prepared for the later sector-relative iteration.
        """

        if cache.sector is None:
            raise RuntimeError(
                f"Sector-relative calculation requires column "
                f"{self.config.sector_column!r}."
            )

        numeric = self._to_numeric(values)

        required_symbols = (
            self.config.minimum_sector_symbols
            if minimum_sector_symbols is None
            else minimum_sector_symbols
        )

        grouping_keys = [
            cache.date,
            cache.sector,
        ]

        grouped = numeric.groupby(
            grouping_keys,
            sort=False,
            observed=True,
        )

        sector_count = grouped.transform("count")

        sector_mean = grouped.transform("mean")

        result = (numeric - sector_mean).where(sector_count >= required_symbols)

        return result.astype(self.config.dtype)

    def _sector_percentile_rank(
        self,
        values: pd.Series,
        cache: CrossSectionalCache,
    ) -> pd.Series:
        """Rank values within each date-sector group.

        Rows without a sector or belonging to a sector with insufficient valid
        symbols remain missing. Larger values always represent stronger
        leadership relative to sector peers.
        """

        if cache.sector is None:
            raise RuntimeError(
                f"Sector-relative calculation requires column "
                f"{self.config.sector_column!r}."
            )

        numeric = self._to_numeric(values)
        grouping_keys = [cache.date, cache.sector]
        grouped = numeric.groupby(
            grouping_keys,
            sort=False,
            observed=True,
        )
        valid_count = grouped.transform("count")
        ordinal_rank = grouped.rank(
            method=self.config.rank_method,
            ascending=True,
            na_option="keep",
        )
        ranked_group = ordinal_rank.groupby(
            grouping_keys,
            sort=False,
            observed=True,
        )
        minimum_rank = ranked_group.transform("min")
        rank_span = ranked_group.transform("max") - minimum_rank
        ranked = (ordinal_rank - minimum_rank) / rank_span
        ranked = ranked.mask(
            ordinal_rank.notna() & rank_span.le(EPS),
            0.5,
        )
        ranked = ranked.where(valid_count >= self.config.minimum_sector_symbols)
        ranked = ranked.where(cache.eligible_row_mask)
        return ranked.astype(self.config.dtype)

    ###########################################################################
    # Feature Registration
    ###########################################################################

    def _reject_feature_collisions(self, df: pd.DataFrame) -> None:
        """Reject inputs that already contain generator-owned feature names."""

        prefix = f"{self.config.feature_prefix}_"
        collisions = sorted(
            str(column)
            for column in df.columns
            if isinstance(column, str) and column.startswith(prefix)
        )
        if collisions:
            raise ValueError(
                "Cross-sectional feature columns already exist and would be "
                f"overwritten: {collisions}."
            )

    def _register_features(
        self,
        *columns: str,
    ) -> None:
        """
        Register model-facing feature columns without duplicates.
        """

        for column in columns:
            if column not in self.generated_features:
                self.generated_features.append(column)

    ###########################################################################
    # Sanitization
    ###########################################################################

    @staticmethod
    def _sanitize(
        df: pd.DataFrame,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """
        Replace infinity with NaN only in newly generated feature columns.

        Cross-sectional NaN values are intentionally retained so downstream
        preprocessing can distinguish insufficient universe coverage from a
        genuine neutral feature value.
        """

        generated = [column for column in columns if column in df.columns]
        if generated:
            df.loc[:, generated] = df.loc[:, generated].replace(
                [np.inf, -np.inf],
                np.nan,
            )
        return df

    ###########################################################################
    # Metadata
    ###########################################################################

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """
        Names of model-facing features generated by this instance.
        """

        return tuple(self.generated_features)

    @property
    def internal_columns(self) -> tuple[str, ...]:
        """
        Names of internal helper columns generated by this instance.
        """

        return tuple(self._internal_columns)

    ###############################################################################
    # Source Column Resolution
    ###############################################################################

    def _resolve_source_columns(
        self,
        df: pd.DataFrame,
        columns: Sequence[str],
        *,
        context: str,
    ) -> tuple[str, ...]:
        """
        Resolve configured source columns.

        Parameters
        ----------
        df
            Cross-sectional panel.

        columns
            Configured feature columns.

        context
            Human-readable feature-group name used in error messages.

        Returns
        -------
        tuple[str, ...]
            Existing source columns.

        Raises
        ------
        KeyError
            If configured columns are missing and strict source validation is
            enabled.
        """

        existing = tuple(column for column in columns if column in df.columns)

        missing = tuple(column for column in columns if column not in df.columns)

        if missing and self.config.strict_source_columns:
            raise KeyError(
                f"{context} cross-sectional features require missing "
                f"source columns: {list(missing)}."
            )

        return existing

    ###############################################################################
    # Feature Naming
    ###############################################################################

    def _feature_name(
        self,
        source: str,
        suffix: str,
    ) -> str:
        """
        Construct a consistent cross-sectional feature name.
        """

        normalized_source = (
            source.strip().replace(" ", "_").replace("/", "_").replace("-", "_")
        )

        return f"{self.config.feature_prefix}_{normalized_source}_{suffix}"

    ###############################################################################
    # Risk Polarity Utility
    ###############################################################################

    def _align_polarity(
        self,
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

    ###############################################################################
    # Risk-Quality Composite
    ###############################################################################

    def _risk_quality_score(
        self,
        df: pd.DataFrame,
        *,
        safety_columns: Sequence[str],
        quality_columns: Sequence[str],
    ) -> pd.Series:
        """
        Combine cross-sectional safety and risk-adjusted quality ranks.

        The score lies in [0, 1]:

            0 -> weak risk profile
            1 -> strong risk profile

        Weighting
        ---------
        Safety:               65%
        Risk-adjusted quality: 35%

        When only one component group is available, its own mean is used.
        Missing component values are ignored only when at least one valid
        component exists for that row.
        """

        safety_score: pd.Series | None = None
        quality_score: pd.Series | None = None

        ###########################################################################
        # Average safety ranks
        ###########################################################################

        if safety_columns:
            safety_score = (
                df[list(safety_columns)]
                .astype(np.float64)
                .mean(
                    axis=1,
                    skipna=True,
                )
            )

            no_safety_data = df[list(safety_columns)].notna().sum(axis=1).eq(0)

            safety_score = safety_score.mask(no_safety_data)

        ###########################################################################
        # Average risk-adjusted quality ranks
        ###########################################################################

        if quality_columns:
            quality_score = (
                df[list(quality_columns)]
                .astype(np.float64)
                .mean(
                    axis=1,
                    skipna=True,
                )
            )

            no_quality_data = df[list(quality_columns)].notna().sum(axis=1).eq(0)

            quality_score = quality_score.mask(no_quality_data)

        ###########################################################################
        # Combine available component groups
        ###########################################################################

        if safety_score is not None and quality_score is not None:
            score = 0.65 * safety_score + 0.35 * quality_score

            only_safety = safety_score.notna() & quality_score.isna()

            only_quality = safety_score.isna() & quality_score.notna()

            score = score.where(~(only_safety | only_quality))

            score = score.mask(
                only_safety,
                safety_score,
            )

            score = score.mask(
                only_quality,
                quality_score,
            )

        elif safety_score is not None:
            score = safety_score

        elif quality_score is not None:
            score = quality_score

        else:
            score = pd.Series(
                np.nan,
                index=df.index,
                dtype=np.float64,
            )

        return score.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Technical Group Generator
    ###############################################################################

    def _generate_technical_group(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
        *,
        source_columns: Sequence[str],
        context: str,
        group_name: str,
    ) -> tuple[pd.DataFrame, list[str]]:
        """
        Generate cross-sectional features for one technical feature family.

        Parameters
        ----------
        df
            Long-format market panel.

        cache
            Cross-sectional metadata.

        source_columns
            Configured source features belonging to the technical family.

        context
            Human-readable name used for validation errors.

        group_name
            Name used for the group's composite score.

        Returns
        -------
        tuple[pd.DataFrame, list[str]]
            Updated DataFrame and generated directionally aligned rank columns.

        Notes
        -----
        All generated values use the same polarity:

            larger value = stronger or more constructive technical structure
        """

        if not any(
            (
                self.config.include_technical_ranks,
                self.config.include_technical_zscores,
                self.config.include_technical_excess,
            )
        ):
            return df, []

        resolved_columns = self._resolve_source_columns(
            df,
            source_columns,
            context=context,
        )

        lower_is_better = set(self.config.lower_is_better_technical_features)

        generated_columns: list[str] = []
        rank_columns: list[str] = []

        for source_column in resolved_columns:
            source = self._to_numeric(df[source_column])

            invert = source_column in lower_is_better

            #######################################################################
            # Technical strength percentile rank
            #######################################################################

            if self.config.include_technical_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "StrengthRank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=not invert),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

                rank_columns.append(rank_column)

            #######################################################################
            # Technical strength z-score
            #######################################################################

            if self.config.include_technical_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "StrengthZScore",
                )

                zscore = self._zscore(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(
                        self._align_polarity(zscore, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(zscore_column)

            #######################################################################
            # Technical excess
            #######################################################################

            if self.config.include_technical_excess:
                excess_column = self._feature_name(
                    source_column,
                    "StrengthExcess",
                )

                excess = self._demean(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=excess_column,
                    values=pd.Series(
                        self._align_polarity(excess, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(excess_column)

        ###########################################################################
        # Family-level composite
        ###########################################################################

        if self.config.include_group_scores and rank_columns:
            df = self.flush_feature_batch(df, continue_batch=True)
            group_score_column = (
                f"{self.config.feature_prefix}_{group_name}StrengthScore"
            )

            self.add_feature(
                df=df,
                name=group_score_column,
                values=pd.Series(
                    self._mean_rank_score(
                        df,
                        columns=rank_columns,
                        minimum_components=self.config.minimum_group_components,
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(group_score_column)

            rank_columns.append(group_score_column)

        self._register_features(*generated_columns)

        return df, rank_columns

    ###############################################################################
    # Mean Rank Composite
    ###############################################################################

    def _mean_rank_score(
        self,
        df: pd.DataFrame,
        *,
        columns: Sequence[str],
        minimum_components: int = 1,
    ) -> pd.Series:
        """
        Calculate a row-wise mean of bounded percentile-rank features.

        Parameters
        ----------
        df
            Feature panel.

        columns
            Percentile-rank columns expected to lie in [0, 1].

        minimum_components
            Minimum number of non-missing components required for an output.

        Returns
        -------
        pd.Series
            Composite score in [0, 1].
        """

        if not columns:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=self.config.dtype,
            )

        values = (
            df[list(columns)]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
        )

        valid_count = values.notna().sum(axis=1)

        score = values.mean(
            axis=1,
            skipna=True,
        )

        score = score.where(valid_count >= minimum_components)

        return score.clip(0.0, 1.0).astype(self.config.dtype)

    def _weighted_group_score(
        self,
        df: pd.DataFrame,
        *,
        group_columns: dict[str, str],
        group_weights: dict[str, float],
    ) -> pd.Series:
        """Combine available technical-family scores with normalized weights."""

        return self._weighted_dimension_score(
            df,
            dimensions=group_columns,
            weights=group_weights,
            minimum_dimensions=self.config.minimum_group_components,
        )

    ###############################################################################
    # Composite Component Resolution
    ###############################################################################

    def _resolve_composite_columns(
        self,
        df: pd.DataFrame,
        columns: Sequence[str],
    ) -> tuple[str, ...]:
        """
        Return composite source columns that exist in the DataFrame.

        Unlike raw source-feature resolution, composite resolution is intentionally
        non-strict because some upstream feature families may be disabled.
        """

        return tuple(column for column in columns if column in df.columns)

    ###############################################################################
    # Composite Component Sanitization
    ###############################################################################

    def _bounded_score_frame(
        self,
        df: pd.DataFrame,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """
        Extract numeric component scores and constrain them to [0, 1].
        """

        if not columns:
            return pd.DataFrame(
                index=df.index,
            )

        return (
            df[list(columns)]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

    ###############################################################################
    # Generic Composite Score
    ###############################################################################

    def _composite_mean(
        self,
        df: pd.DataFrame,
        *,
        columns: Sequence[str],
        minimum_components: int | None = None,
    ) -> pd.Series:
        """
        Calculate an equally weighted composite of bounded score columns.

        Parameters
        ----------
        df
            Feature panel.

        columns
            Candidate component columns.

        minimum_components
            Minimum number of available components required for each row.

        Returns
        -------
        pd.Series
            Composite score in [0, 1].
        """

        resolved = self._resolve_composite_columns(
            df,
            columns,
        )

        if not resolved:
            return pd.Series(
                np.nan,
                index=df.index,
                dtype=self.config.dtype,
            )

        values = self._bounded_score_frame(
            df,
            resolved,
        )

        required = (
            minimum_components
            if minimum_components is not None
            else self.config.minimum_composite_components
        )

        valid_count = values.notna().sum(axis=1)

        score = values.mean(
            axis=1,
            skipna=True,
        )

        score = score.where(valid_count >= required)

        return score.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Weighted Dimension Composite
    ###############################################################################

    def _weighted_dimension_score(
        self,
        df: pd.DataFrame,
        *,
        dimensions: dict[str, str],
        weights: dict[str, float],
        minimum_dimensions: int,
    ) -> pd.Series:
        """
        Combine available cross-sectional dimensions using configured weights.

        Missing dimensions are ignored and remaining weights are renormalized
        independently for each row.
        """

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

        for dimension_name, column in dimensions.items():
            if column not in df.columns:
                continue

            weight = float(
                weights.get(
                    dimension_name,
                    0.0,
                )
            )

            if weight <= 0:
                continue

            values = self._to_numeric(df[column]).clip(0.0, 1.0)

            valid = values.notna()

            weighted_sum = weighted_sum.add(
                values.fillna(0.0) * weight,
                fill_value=0.0,
            )

            available_weight = available_weight.add(
                valid.astype(np.float64) * weight,
                fill_value=0.0,
            )

            valid_dimension_count = valid_dimension_count.add(
                valid.astype(np.int16),
                fill_value=0,
            )

        score = weighted_sum / available_weight.replace(
            0.0,
            np.nan,
        )

        score = score.where(valid_dimension_count >= minimum_dimensions)

        return score.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Symbol-Time Ordering
    ###############################################################################

    def _symbol_time_order(
        self,
        df: pd.DataFrame,
    ) -> pd.Index:
        """
        Return row indices sorted by symbol and trading date.

        A stable sort preserves deterministic ordering when the input index is not
        sequential.
        """

        return df.sort_values(
            [
                self.config.symbol_column,
                self.config.date_column,
            ],
            kind="stable",
        ).index

    ###############################################################################
    # Intelligence Dimension Resolution
    ###############################################################################

    def _resolve_intelligence_dimensions(
        self,
        df: pd.DataFrame,
    ) -> tuple[str, ...]:
        """
        Return available high-level cross-sectional dimension columns.
        """

        return tuple(
            column
            for column in self.config.intelligence_dimension_columns
            if column in df.columns
        )

    ###############################################################################
    # Intelligence Dimension Frame
    ###############################################################################

    def _intelligence_frame(
        self,
        df: pd.DataFrame,
        columns: Sequence[str],
    ) -> pd.DataFrame:
        """
        Return bounded intelligence dimensions in [0, 1].
        """

        if not columns:
            return pd.DataFrame(
                index=df.index,
            )

        return (
            df[list(columns)]
            .apply(
                pd.to_numeric,
                errors="coerce",
            )
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .clip(
                lower=0.0,
                upper=1.0,
            )
        )

    ###############################################################################
    # Dimension Agreement
    ###############################################################################

    def _dimension_agreement(
        self,
        values: pd.DataFrame,
    ) -> pd.Series:
        """
        Measure agreement among bounded opportunity dimensions.

        Calculation
        -----------
        Agreement = 1 - 2 * standard deviation

        Since bounded scores lie in [0, 1], the theoretical maximum standard
        deviation is approximately 0.5. The result is clipped to [0, 1].

        Interpretation
        --------------
        1.0
            Dimensions strongly agree.

        0.0
            Dimensions are highly dispersed or contradictory.
        """

        valid_count = values.notna().sum(axis=1)

        dispersion = values.std(
            axis=1,
            skipna=True,
            ddof=0,
        )

        agreement = 1.0 - 2.0 * dispersion

        agreement = agreement.where(
            valid_count >= self.config.minimum_intelligence_dimensions
        )

        return agreement.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Leadership Breadth
    ###############################################################################

    def _leadership_breadth(
        self,
        values: pd.DataFrame,
    ) -> pd.Series:
        """
        Calculate the fraction of available dimensions exceeding the configured
        leadership threshold.

        A value of 1 means every available opportunity dimension shows leadership.
        """

        valid = values.notna()

        valid_count = valid.sum(axis=1)

        leading_count = (values.ge(self.config.leadership_threshold) & valid).sum(
            axis=1
        )

        breadth = leading_count / valid_count.replace(0, np.nan)

        breadth = breadth.where(
            valid_count >= self.config.minimum_intelligence_dimensions
        )

        return breadth.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Opportunity Balance
    ###############################################################################

    def _opportunity_balance(
        self,
        values: pd.DataFrame,
        agreement: pd.Series,
    ) -> pd.Series:
        """
        Measure whether opportunity quality is both strong and balanced.

        Uses the geometric mean of:

        - average dimension strength;
        - dimension agreement.
        """

        valid_count = values.notna().sum(axis=1)

        mean_strength = values.mean(
            axis=1,
            skipna=True,
        )

        score = np.sqrt(mean_strength.clip(0.0, 1.0) * agreement.clip(0.0, 1.0))

        score = score.where(valid_count >= self.config.minimum_intelligence_dimensions)

        return score.clip(0.0, 1.0).astype(self.config.dtype)

    ###############################################################################
    # Rank Momentum
    ###############################################################################

    def _symbol_difference(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        periods: int,
    ) -> pd.Series:
        """
        Calculate the change in a feature for each symbol over a specified number
        of observations.

        Positive values indicate improving cross-sectional leadership.
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                self.config.symbol_column: df.loc[
                    ordered_index,
                    self.config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        difference = ordered.groupby(
            self.config.symbol_column,
            sort=False,
            observed=True,
        )["__value__"].diff(periods)

        return difference.reindex(df.index).astype(self.config.dtype)

    ###############################################################################
    # Rank Stability
    ###############################################################################

    def _symbol_rolling_stability(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        window: int,
    ) -> pd.Series:
        """
        Measure the stability of a symbol's cross-sectional score.

        Stability is calculated as:

            1 - rolling standard deviation / 0.5

        Output lies in [0, 1].
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                self.config.symbol_column: df.loc[
                    ordered_index,
                    self.config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        rolling_std = (
            ordered.groupby(
                self.config.symbol_column,
                sort=False,
                observed=True,
            )["__value__"]
            .rolling(
                window=window,
                min_periods=max(
                    2,
                    window // 2,
                ),
            )
            .std(ddof=0)
            .reset_index(
                level=0,
                drop=True,
            )
        )

        stability = 1.0 - rolling_std / 0.5

        return stability.clip(0.0, 1.0).reindex(df.index).astype(self.config.dtype)

    ###############################################################################
    # Relative Acceleration
    ###############################################################################

    def _symbol_relative_acceleration(
        self,
        df: pd.DataFrame,
        values: pd.Series,
        *,
        short_window: int,
        long_window: int,
    ) -> pd.Series:
        """
        Compare recent cross-sectional leadership with its longer-term baseline.

        Positive values indicate accelerating relative leadership.
        """

        ordered_index = self._symbol_time_order(df)

        ordered = pd.DataFrame(
            {
                self.config.symbol_column: df.loc[
                    ordered_index,
                    self.config.symbol_column,
                ],
                "__value__": self._to_numeric(values.loc[ordered_index]),
            },
            index=ordered_index,
        )

        grouped = ordered.groupby(
            self.config.symbol_column,
            sort=False,
            observed=True,
        )["__value__"]

        short_mean = (
            grouped.rolling(
                window=short_window,
                min_periods=short_window,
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
                min_periods=long_window,
            )
            .mean()
            .reset_index(
                level=0,
                drop=True,
            )
        )

        acceleration = short_mean - long_mean

        return acceleration.clip(-1.0, 1.0).reindex(df.index).astype(self.config.dtype)

    ###############################################################################
    # Iteration 2
    # Return and Momentum Cross-Sectional Features
    ###############################################################################

    def _return_momentum_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date return and momentum rankings.

        Return Features
        ---------------
        For every configured return source:

            CS_<source>_Rank
            CS_<source>_ZScore
            CS_<source>_Excess

        Momentum Features
        -----------------
        For every configured momentum source:

            CS_<source>_Rank
            CS_<source>_ZScore

        Notes
        -----
        All calculations are performed independently for each trading date.

        Larger source values receive larger ranks. A value of 1.0 therefore
        identifies the strongest stock in that date's valid universe.

        Dates failing the configured minimum-universe or feature-coverage
        requirements receive NaN rather than artificial neutral values.
        """

        return_enabled = any(
            (
                self.config.include_return_ranks,
                self.config.include_return_zscores,
                self.config.include_excess_returns,
            )
        )
        return_columns = (
            self._resolve_source_columns(
                df,
                self.config.return_feature_columns,
                context="Return",
            )
            if return_enabled
            else ()
        )

        momentum_enabled = any(
            (
                self.config.include_momentum_ranks,
                self.config.include_momentum_zscores,
            )
        )
        momentum_columns = (
            self._resolve_source_columns(
                df,
                self.config.momentum_feature_columns,
                context="Momentum",
            )
            if momentum_enabled
            else ()
        )

        generated_columns: list[str] = []

        ###########################################################################
        # Return features
        ###########################################################################

        for source_column in return_columns:
            source = self._to_numeric(df[source_column])

            #######################################################################
            # Percentile rank
            #
            # 0 -> weakest return
            # 1 -> strongest return
            #######################################################################

            if self.config.include_return_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "Rank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=True),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

            #######################################################################
            # Robust or standard cross-sectional z-score
            #######################################################################

            if self.config.include_return_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "ZScore",
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(self._zscore(source, cache), index=df.index),
                )

                generated_columns.append(zscore_column)

            #######################################################################
            # Excess return
            #
            # Stock return minus same-date universe mean.
            #######################################################################

            if self.config.include_excess_returns:
                excess_column = self._feature_name(
                    source_column,
                    "Excess",
                )

                self.add_feature(
                    df=df,
                    name=excess_column,
                    values=pd.Series(self._demean(source, cache), index=df.index),
                )

                generated_columns.append(excess_column)

        ###########################################################################
        # Momentum features
        ###########################################################################

        for source_column in momentum_columns:
            source = self._to_numeric(df[source_column])

            #######################################################################
            # Percentile rank
            #######################################################################

            if self.config.include_momentum_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "Rank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=True),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

            #######################################################################
            # Cross-sectional z-score
            #######################################################################

            if self.config.include_momentum_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "ZScore",
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(self._zscore(source, cache), index=df.index),
                )

                generated_columns.append(zscore_column)

        ###########################################################################
        # Register generated model features
        ###########################################################################

        self._register_features(*generated_columns)

        return df

    ###############################################################################
    # Iteration 3
    # Volume and Liquidity Cross-Sectional Features
    ###############################################################################

    def _volume_liquidity_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date volume and liquidity features.

        Volume Features
        ---------------
        For every configured volume source:

            CS_<source>_Rank
            CS_<source>_ZScore

        Liquidity Features
        ------------------
        For every configured liquidity source:

            CS_<source>_Rank
            CS_<source>_ZScore
            CS_<source>_Excess

        Notes
        -----
        All calculations are performed independently for each trading date.

        Rank direction is source dependent:

        - Larger turnover or traded value is generally better.
        - Lower illiquidity is generally better.
        """

        volume_enabled = any(
            (
                self.config.include_volume_ranks,
                self.config.include_volume_zscores,
            )
        )
        volume_columns = (
            self._resolve_source_columns(
                df,
                self.config.volume_feature_columns,
                context="Volume",
            )
            if volume_enabled
            else ()
        )

        liquidity_enabled = any(
            (
                self.config.include_liquidity_ranks,
                self.config.include_liquidity_zscores,
                self.config.include_liquidity_excess,
            )
        )
        liquidity_columns = (
            self._resolve_source_columns(
                df,
                self.config.liquidity_feature_columns,
                context="Liquidity",
            )
            if liquidity_enabled
            else ()
        )

        generated_columns: list[str] = []

        ###########################################################################
        # Volume participation features
        ###########################################################################

        for source_column in volume_columns:
            source = self._to_numeric(df[source_column])

            #######################################################################
            # Volume percentile rank
            #######################################################################

            if self.config.include_volume_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "Rank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=True),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

            #######################################################################
            # Volume cross-sectional z-score
            #######################################################################

            if self.config.include_volume_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "ZScore",
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(self._zscore(source, cache), index=df.index),
                )

                generated_columns.append(zscore_column)

        ###########################################################################
        # Liquidity features
        ###########################################################################

        descending_features = set(self.config.descending_liquidity_features)

        for source_column in liquidity_columns:
            source = self._to_numeric(df[source_column])

            #######################################################################
            # Rank direction
            #
            # For illiquidity measures:
            #
            #     lower raw value -> better liquidity -> higher rank
            #######################################################################

            ascending = source_column not in descending_features

            #######################################################################
            # Liquidity rank
            #######################################################################

            if self.config.include_liquidity_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "Rank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=ascending),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

            #######################################################################
            # Liquidity z-score
            #
            # Z-score polarity is aligned so positive always means more liquid.
            #######################################################################

            if self.config.include_liquidity_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "ZScore",
                )

                zscore = self._zscore(
                    source,
                    cache,
                )

                if source_column in descending_features:
                    zscore = -zscore

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(zscore.astype(self.config.dtype), index=df.index),
                )

                generated_columns.append(zscore_column)

            #######################################################################
            # Liquidity excess
            #
            # Positive values always mean better-than-market liquidity.
            #######################################################################

            if self.config.include_liquidity_excess:
                excess_column = self._feature_name(
                    source_column,
                    "Excess",
                )

                excess = self._demean(
                    source,
                    cache,
                )

                if source_column in descending_features:
                    excess = -excess

                self.add_feature(
                    df=df,
                    name=excess_column,
                    values=pd.Series(excess.astype(self.config.dtype), index=df.index),
                )

                generated_columns.append(excess_column)

        ###########################################################################
        # Register generated features
        ###########################################################################

        self._register_features(*generated_columns)

        ###############################################################################
        # Composite participation features
        ###############################################################################

        relative_volume_rank = self._feature_name(
            "RelativeVolume20",
            "Rank",
        )

        value_rank = self._feature_name(
            VALUE,
            "Rank",
        )

        volume_zscore = self._feature_name(
            "VolumeZScore20",
            "ZScore",
        )

        available_participation_features = [
            column
            for column in (
                relative_volume_rank,
                value_rank,
                volume_zscore,
            )
            if column in df.columns
        ]

        if available_participation_features:
            participation_column = (
                f"{self.config.feature_prefix}_MarketParticipationScore"
            )

            participation_values = pd.concat(
                [
                    df[column].astype(np.float64)
                    for column in available_participation_features
                ],
                axis=1,
            )

            normalized_components = participation_values.copy()

            for column in normalized_components.columns:
                if column.endswith("_ZScore"):
                    normalized_components[column] = (
                        np.tanh(normalized_components[column] / 2.0) + 1.0
                    ) / 2.0

            self.add_feature(
                df=df,
                name=participation_column,
                values=pd.Series(
                    normalized_components.mean(axis=1, skipna=False)
                    .clip(0.0, 1.0)
                    .astype(self.config.dtype),
                    index=df.index,
                ),
            )

            generated_columns.append(participation_column)

        return df

    ###############################################################################
    # Iteration 4
    # Volatility and Risk Cross-Sectional Features
    ###############################################################################

    def _volatility_risk_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date volatility and risk features.

        Volatility Features
        -------------------
        For every configured volatility source:

            CS_<source>_SafetyRank
            CS_<source>_SafetyZScore
            CS_<source>_SafetyExcess

        Downside-Risk Features
        ----------------------
        For every configured downside-risk source:

            CS_<source>_SafetyRank
            CS_<source>_SafetyZScore

        Risk-Adjusted Features
        ----------------------
        For every configured risk-adjusted source:

            CS_<source>_QualityRank
            CS_<source>_QualityZScore

        Composite Feature
        -----------------
            CS_RiskQualityScore

        Notes
        -----
        All calculations are performed independently for each trading date.

        Generated features use a consistent polarity:

            larger value = safer or better risk-adjusted profile
        """

        volatility_enabled = any(
            (
                self.config.include_volatility_ranks,
                self.config.include_volatility_zscores,
                self.config.include_volatility_excess,
            )
        )
        volatility_columns = (
            self._resolve_source_columns(
                df,
                self.config.volatility_feature_columns,
                context="Volatility",
            )
            if volatility_enabled
            else ()
        )

        downside_enabled = any(
            (
                self.config.include_downside_risk_ranks,
                self.config.include_downside_risk_zscores,
            )
        )
        downside_columns = (
            self._resolve_source_columns(
                df,
                self.config.downside_risk_feature_columns,
                context="Downside risk",
            )
            if downside_enabled
            else ()
        )

        risk_adjusted_enabled = any(
            (
                self.config.include_risk_adjusted_ranks,
                self.config.include_risk_adjusted_zscores,
            )
        )
        risk_adjusted_columns = (
            self._resolve_source_columns(
                df,
                self.config.risk_adjusted_feature_columns,
                context="Risk-adjusted performance",
            )
            if risk_adjusted_enabled
            else ()
        )

        lower_is_better = set(self.config.lower_is_better_risk_features)

        generated_columns: list[str] = []
        safety_components: list[str] = []
        quality_components: list[str] = []

        ###########################################################################
        # Volatility features
        ###########################################################################

        for source_column in volatility_columns:
            source = self._to_numeric(df[source_column])

            invert = source_column in lower_is_better

            #######################################################################
            # Safety percentile rank
            #
            # For volatility:
            #     lower raw volatility -> higher safety rank
            #######################################################################

            if self.config.include_volatility_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "SafetyRank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=not invert),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

                safety_components.append(rank_column)

            #######################################################################
            # Safety z-score
            #######################################################################

            if self.config.include_volatility_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "SafetyZScore",
                )

                zscore = self._zscore(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(
                        self._align_polarity(zscore, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(zscore_column)

            #######################################################################
            # Safety excess
            #
            # Positive means safer than the same-date market average.
            #######################################################################

            if self.config.include_volatility_excess:
                excess_column = self._feature_name(
                    source_column,
                    "SafetyExcess",
                )

                excess = self._demean(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=excess_column,
                    values=pd.Series(
                        self._align_polarity(excess, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(excess_column)

        ###########################################################################
        # Downside-risk features
        ###########################################################################

        for source_column in downside_columns:
            source = self._to_numeric(df[source_column])

            invert = source_column in lower_is_better

            #######################################################################
            # Downside-risk safety rank
            #######################################################################

            if self.config.include_downside_risk_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "SafetyRank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=not invert),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

                safety_components.append(rank_column)

            #######################################################################
            # Downside-risk safety z-score
            #######################################################################

            if self.config.include_downside_risk_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "SafetyZScore",
                )

                zscore = self._zscore(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(
                        self._align_polarity(zscore, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(zscore_column)

        ###########################################################################
        # Risk-adjusted performance features
        ###########################################################################

        for source_column in risk_adjusted_columns:
            source = self._to_numeric(df[source_column])

            invert = source_column in lower_is_better

            #######################################################################
            # Risk-adjusted quality rank
            #######################################################################

            if self.config.include_risk_adjusted_ranks:
                rank_column = self._feature_name(
                    source_column,
                    "QualityRank",
                )

                self.add_feature(
                    df=df,
                    name=rank_column,
                    values=pd.Series(
                        self._percentile_rank(source, cache, ascending=not invert),
                        index=df.index,
                    ),
                )

                generated_columns.append(rank_column)

                quality_components.append(rank_column)

            #######################################################################
            # Risk-adjusted quality z-score
            #######################################################################

            if self.config.include_risk_adjusted_zscores:
                zscore_column = self._feature_name(
                    source_column,
                    "QualityZScore",
                )

                zscore = self._zscore(
                    source,
                    cache,
                )

                self.add_feature(
                    df=df,
                    name=zscore_column,
                    values=pd.Series(
                        self._align_polarity(zscore, lower_is_better=invert).astype(
                            self.config.dtype
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(zscore_column)

        ###########################################################################
        # Composite cross-sectional risk-quality score
        ###########################################################################

        if self.config.include_cross_sectional_risk_score:
            df = self.flush_feature_batch(df, continue_batch=True)
            risk_score_column = f"{self.config.feature_prefix}_RiskQualityScore"

            self.add_feature(
                df=df,
                name=risk_score_column,
                values=pd.Series(
                    self._risk_quality_score(
                        df,
                        safety_columns=safety_components,
                        quality_columns=quality_components,
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(risk_score_column)

        ###########################################################################
        # Register generated features
        ###########################################################################

        self._register_features(*generated_columns)

        return df

    ###############################################################################
    # Iteration 5
    # Technical-Strength Cross-Sectional Features
    ###############################################################################

    def _technical_strength_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate same-date cross-sectional technical-strength features.

        Technical Families
        ------------------
        1. Trend
        2. Moving averages
        3. Support and resistance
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
        This method does not recalculate technical indicators. It consumes
        precomputed single-symbol features and measures their same-date relative
        strength across the investable universe.
        """

        ###########################################################################
        # Trend group
        ###########################################################################

        df, trend_components = self._generate_technical_group(
            df,
            cache,
            source_columns=self.config.trend_feature_columns,
            context="Trend technical strength",
            group_name="Trend",
        )
        df = self.flush_feature_batch(df, continue_batch=True)

        ###########################################################################
        # Moving-average group
        ###########################################################################

        df, moving_average_components = self._generate_technical_group(
            df,
            cache,
            source_columns=self.config.moving_average_feature_columns,
            context="Moving-average technical strength",
            group_name="MovingAverage",
        )
        df = self.flush_feature_batch(df, continue_batch=True)

        ###########################################################################
        # Support/resistance group
        ###########################################################################

        df, support_resistance_components = self._generate_technical_group(
            df,
            cache,
            source_columns=(self.config.support_resistance_feature_columns),
            context="Support/resistance technical strength",
            group_name="SupportResistance",
        )
        df = self.flush_feature_batch(df, continue_batch=True)

        ###########################################################################
        # Ichimoku group
        ###########################################################################

        df, ichimoku_components = self._generate_technical_group(
            df,
            cache,
            source_columns=self.config.ichimoku_feature_columns,
            context="Ichimoku technical strength",
            group_name="Ichimoku",
        )
        df = self.flush_feature_batch(df, continue_batch=True)

        ###########################################################################
        # Overall technical-strength composite
        ###########################################################################

        if self.config.include_technical_strength_score:
            score_column = f"{self.config.feature_prefix}_TechnicalStrengthScore"

            group_score_columns = {
                "trend": f"{self.config.feature_prefix}_TrendStrengthScore",
                "moving_average": f"{self.config.feature_prefix}_"
                "MovingAverageStrengthScore",
                "support_resistance": f"{self.config.feature_prefix}_"
                "SupportResistanceStrengthScore",
                "ichimoku": f"{self.config.feature_prefix}_IchimokuStrengthScore",
            }

            group_weights = dict(
                zip(
                    group_score_columns.keys(),
                    self.config.technical_group_weights,
                    strict=True,
                )
            )

            self.add_feature(
                df=df,
                name=score_column,
                values=pd.Series(
                    self._weighted_group_score(
                        df,
                        group_columns=group_score_columns,
                        group_weights=group_weights,
                    ),
                    index=df.index,
                ),
            )

            self._register_features(score_column)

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
        """Generate return and technical leadership relative to sector peers.

        Sector membership is optional. When it is unavailable, the stage is a
        no-op and later composites renormalize across the dimensions that are
        present. Calculations use only rows from the same trading date and
        sector, so they introduce no temporal look-ahead.
        """

        if cache.sector is None:
            return df

        prefix = self.config.feature_prefix
        generated_columns: list[str] = []

        return_components = self._resolve_composite_columns(
            df,
            self.config.return_rank_columns,
        )
        if return_components:
            return_strength = self._composite_mean(
                df,
                columns=return_components,
            )
            return_column = f"{prefix}_SectorReturnLeadershipScore"
            self.add_feature(
                df=df,
                name=return_column,
                values=pd.Series(
                    self._sector_percentile_rank(return_strength, cache), index=df.index
                ),
            )
            generated_columns.append(return_column)

        technical_score_column = f"{prefix}_TechnicalStrengthScore"
        if technical_score_column in df.columns:
            technical_strength = self._to_numeric(df[technical_score_column])
        else:
            technical_components = self._resolve_composite_columns(
                df,
                self.config.technical_component_columns,
            )
            technical_strength = self._composite_mean(
                df,
                columns=technical_components,
            )

        if technical_strength.notna().any():
            technical_column = f"{prefix}_SectorTechnicalLeadershipScore"
            self.add_feature(
                df=df,
                name=technical_column,
                values=pd.Series(
                    self._sector_percentile_rank(technical_strength, cache),
                    index=df.index,
                ),
            )
            generated_columns.append(technical_column)

        self._register_features(*generated_columns)
        return df

    ###############################################################################
    # Iteration 7
    # Cross-Sectional Composite Features
    ###############################################################################

    def _composite_features(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate high-level cross-sectional composite features.

        Produced Features
        -----------------
        CS_ReturnLeadershipScore

        CS_MomentumLeadershipScore

        CS_ParticipationQualityScore

        CS_RelativeRiskScore

        CS_RelativeTechnicalScore

        CS_SectorLeadershipScore

        CS_CrossSectionalOpportunityScore

        CS_OpportunityConfirmation

        CS_OpportunityRiskAdjusted

        Notes
        -----
        Composite features summarize upstream cross-sectional dimensions but do
        not replace their individual components.

        All outputs use the same interpretation:

            0 -> weak relative condition
            1 -> strong relative condition
        """

        del cache

        generated_columns: list[str] = []

        prefix = self.config.feature_prefix

        ###########################################################################
        # 1. Return leadership
        ###########################################################################

        return_score_column = f"{prefix}_ReturnLeadershipScore"

        if self.config.include_return_leadership_score:
            self.add_feature(
                df=df,
                name=return_score_column,
                values=pd.Series(
                    self._composite_mean(df, columns=self.config.return_rank_columns),
                    index=df.index,
                ),
            )

            generated_columns.append(return_score_column)

        ###########################################################################
        # 2. Momentum leadership
        ###########################################################################

        momentum_score_column = f"{prefix}_MomentumLeadershipScore"

        if self.config.include_momentum_leadership_score:
            self.add_feature(
                df=df,
                name=momentum_score_column,
                values=pd.Series(
                    self._composite_mean(df, columns=self.config.momentum_rank_columns),
                    index=df.index,
                ),
            )

            generated_columns.append(momentum_score_column)

        ###########################################################################
        # 3. Participation quality
        ###########################################################################

        participation_score_column = f"{prefix}_ParticipationQualityScore"

        if self.config.include_participation_quality_score:
            self.add_feature(
                df=df,
                name=participation_score_column,
                values=pd.Series(
                    self._composite_mean(
                        df, columns=self.config.participation_component_columns
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(participation_score_column)

        ###########################################################################
        # 4. Relative risk quality
        ###########################################################################

        risk_score_column = f"{prefix}_RelativeRiskScore"

        if self.config.include_relative_risk_score:
            self.add_feature(
                df=df,
                name=risk_score_column,
                values=pd.Series(
                    self._composite_mean(
                        df, columns=self.config.risk_component_columns
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(risk_score_column)

        ###########################################################################
        # 5. Relative technical quality
        ###########################################################################

        technical_score_column = f"{prefix}_RelativeTechnicalScore"

        if self.config.include_relative_technical_score:
            self.add_feature(
                df=df,
                name=technical_score_column,
                values=pd.Series(
                    self._composite_mean(
                        df, columns=self.config.technical_component_columns
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(technical_score_column)

        ###########################################################################
        # 6. Sector-relative leadership
        ###########################################################################

        sector_score_column = f"{prefix}_SectorLeadershipScore"

        if self.config.include_sector_leadership_score:
            self.add_feature(
                df=df,
                name=sector_score_column,
                values=pd.Series(
                    self._composite_mean(
                        df, columns=self.config.sector_component_columns
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(sector_score_column)

        ###########################################################################
        # 7. Overall cross-sectional opportunity
        ###########################################################################

        opportunity_score_column = f"{prefix}_CrossSectionalOpportunityScore"

        if self.config.include_cross_sectional_opportunity_score:
            dimension_columns = {
                "return": return_score_column,
                "momentum": momentum_score_column,
                "participation": participation_score_column,
                "risk": risk_score_column,
                "technical": technical_score_column,
                "sector": sector_score_column,
            }

            weight_names = (
                "return",
                "momentum",
                "participation",
                "risk",
                "technical",
                "sector",
            )

            dimension_weights = dict(
                zip(
                    weight_names,
                    self.config.opportunity_weights,
                    strict=True,
                )
            )

            self.add_feature(
                df=df,
                name=opportunity_score_column,
                values=pd.Series(
                    self._weighted_dimension_score(
                        df,
                        dimensions=dimension_columns,
                        weights=dimension_weights,
                        minimum_dimensions=self.config.minimum_opportunity_dimensions,
                    ),
                    index=df.index,
                ),
            )

            generated_columns.append(opportunity_score_column)

        ###########################################################################
        # 8. Participation-confirmed opportunity
        ###########################################################################

        confirmation_column = f"{prefix}_OpportunityConfirmation"

        if (
            self.config.apply_participation_confirmation
            and opportunity_score_column in df.columns
            and participation_score_column in df.columns
        ):
            opportunity = self._to_numeric(df[opportunity_score_column])

            participation = self._to_numeric(df[participation_score_column])

            floor = float(self.config.participation_confirmation_floor)

            confirmation_multiplier = floor + (1.0 - floor) * participation

            self.add_feature(
                df=df,
                name=confirmation_column,
                values=pd.Series(
                    (opportunity * confirmation_multiplier)
                    .clip(0.0, 1.0)
                    .astype(self.config.dtype),
                    index=df.index,
                ),
            )

            generated_columns.append(confirmation_column)

        ###########################################################################
        # 9. Risk-adjusted opportunity
        ###########################################################################

        risk_adjusted_column = f"{prefix}_OpportunityRiskAdjusted"

        if (
            self.config.apply_risk_penalty
            and opportunity_score_column in df.columns
            and risk_score_column in df.columns
        ):
            opportunity = self._to_numeric(df[opportunity_score_column])

            risk_quality = self._to_numeric(df[risk_score_column]).clip(
                0.0,
                1.0,
            )

            penalty_strength = float(self.config.risk_penalty_strength)

            risk_multiplier = 1.0 - penalty_strength * (1.0 - risk_quality)

            self.add_feature(
                df=df,
                name=risk_adjusted_column,
                values=pd.Series(
                    (opportunity * risk_multiplier)
                    .clip(0.0, 1.0)
                    .astype(self.config.dtype),
                    index=df.index,
                ),
            )

            generated_columns.append(risk_adjusted_column)

        ###########################################################################
        # Register generated features
        ###########################################################################

        self._register_features(*generated_columns)

        return df

    ###############################################################################
    # Iteration 8
    # Cross-Sectional Intelligence
    ###############################################################################

    def _cross_sectional_intelligence(
        self,
        df: pd.DataFrame,
        cache: CrossSectionalCache,
    ) -> pd.DataFrame:
        """
        Generate high-level cross-sectional intelligence features.

        Produced Features
        -----------------
        CS_DimensionAgreement

        CS_LeadershipBreadth

        CS_OpportunityBalance

        CS_MarketLeaderFlag

        CS_OpportunityRank

        CS_OpportunityZScore

        CS_OpportunityRankMomentum_<window>

        CS_OpportunityRankStability_<window>

        CS_OpportunityAcceleration_<short>_<long>

        Notes
        -----
        All contemporaneous ranking calculations are performed within the same
        trading date.

        Temporal calculations are performed independently within each symbol and
        use only current and historical observations.
        """

        generated_columns: list[str] = []

        prefix = self.config.feature_prefix

        ###########################################################################
        # Resolve high-level dimensions
        ###########################################################################

        dimension_columns = self._resolve_intelligence_dimensions(df)

        dimension_values = self._intelligence_frame(
            df,
            dimension_columns,
        )

        ###########################################################################
        # 1. Dimension agreement
        #
        # Measures whether return, momentum, participation, risk, technical strength,
        # and sector leadership tell a consistent story.
        ###########################################################################

        agreement_column = f"{prefix}_DimensionAgreement"

        if self.config.include_dimension_agreement:
            self.add_feature(
                df=df,
                name=agreement_column,
                values=pd.Series(
                    self._dimension_agreement(dimension_values), index=df.index
                ),
            )

            generated_columns.append(agreement_column)

        ###########################################################################
        # 2. Leadership breadth
        #
        # The proportion of dimensions above the configured leadership threshold.
        ###########################################################################

        breadth_column = f"{prefix}_LeadershipBreadth"

        if self.config.include_leadership_breadth:
            self.add_feature(
                df=df,
                name=breadth_column,
                values=pd.Series(
                    self._leadership_breadth(dimension_values), index=df.index
                ),
            )

            generated_columns.append(breadth_column)

        ###########################################################################
        # 3. Opportunity balance:
        #
        # Measures whether the stock has both:
        #      strong average opportunity quality;
        #      low disagreement among dimensions.
        # This helps distinguish balanced opportunities from narrow, one-factor moves.
        ###########################################################################

        balance_column = f"{prefix}_OpportunityBalance"

        if self.config.include_opportunity_balance:
            if agreement_column in df.columns:
                agreement = self._to_numeric(df[agreement_column])
            else:
                agreement = self._dimension_agreement(dimension_values)

            self.add_feature(
                df=df,
                name=balance_column,
                values=pd.Series(
                    self._opportunity_balance(dimension_values, agreement),
                    index=df.index,
                ),
            )

            generated_columns.append(balance_column)

        ###########################################################################
        # Opportunity source
        ###########################################################################

        opportunity_column = self.config.opportunity_source_column

        if opportunity_column not in df.columns:
            if self.config.strict_source_columns:
                raise KeyError(
                    "Cross-sectional intelligence requires missing "
                    f"opportunity source column: {opportunity_column!r}."
                )

            self._register_features(*generated_columns)

            return df

        opportunity = self._to_numeric(df[opportunity_column])

        ###########################################################################
        # 4. Market-leader indicator:
        #
        # A descriptive indicator:
        # 1 = opportunity score at or above 0.90
        # 0 = below 0.90
        # It is not a buy signal. The threshold is configurable.
        ###########################################################################

        leader_flag_column = f"{prefix}_MarketLeaderFlag"

        if self.config.include_market_leader_flag:
            valid_opportunity = opportunity.notna()

            leader = opportunity >= self.config.market_leader_threshold

            self.add_feature(
                df=df,
                name=leader_flag_column,
                values=pd.Series(
                    leader.astype(np.float32)
                    .where(valid_opportunity)
                    .astype(self.config.dtype),
                    index=df.index,
                ),
            )

            generated_columns.append(leader_flag_column)

        ###########################################################################
        # 5. Re-rank the composite opportunity score
        #
        # Even though the source score is composed from cross-sectional features,
        # ranking it again gives an explicit daily ordering of the final composite.
        ###########################################################################

        opportunity_rank_column = f"{prefix}_OpportunityRank"

        if self.config.include_opportunity_rank:
            self.add_feature(
                df=df,
                name=opportunity_rank_column,
                values=pd.Series(
                    self._percentile_rank(opportunity, cache, ascending=True),
                    index=df.index,
                ),
            )

            generated_columns.append(opportunity_rank_column)

        ###########################################################################
        # 6. Composite-opportunity z-score
        ###########################################################################

        opportunity_zscore_column = f"{prefix}_OpportunityZScore"

        if self.config.include_opportunity_zscore:
            self.add_feature(
                df=df,
                name=opportunity_zscore_column,
                values=pd.Series(self._zscore(opportunity, cache), index=df.index),
            )

            generated_columns.append(opportunity_zscore_column)

        ###########################################################################
        # Temporal intelligence source
        ###########################################################################

        temporal_source = (
            df[opportunity_rank_column]
            if opportunity_rank_column in df.columns
            else opportunity
        )

        ###########################################################################
        # 7. Opportunity-rank momentum
        ###########################################################################

        if self.config.include_rank_momentum:
            for window in self.config.rank_momentum_windows:
                momentum_column = f"{prefix}_OpportunityRankMomentum_{window}"

                self.add_feature(
                    df=df,
                    name=momentum_column,
                    values=pd.Series(
                        self._symbol_difference(df, temporal_source, periods=window),
                        index=df.index,
                    ),
                )

                generated_columns.append(momentum_column)

        ###########################################################################
        # 8. Opportunity-rank stability
        ###########################################################################

        if self.config.include_rank_stability:
            for window in self.config.rank_stability_windows:
                stability_column = f"{prefix}_OpportunityRankStability_{window}"

                self.add_feature(
                    df=df,
                    name=stability_column,
                    values=pd.Series(
                        self._symbol_rolling_stability(
                            df, temporal_source, window=window
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(stability_column)

        ###########################################################################
        # 9. Relative-leadership acceleration
        ###########################################################################

        if self.config.include_relative_acceleration:
            for (
                short_window,
                long_window,
            ) in self.config.relative_acceleration_windows:
                acceleration_column = (
                    f"{prefix}_OpportunityAcceleration_{short_window}_{long_window}"
                )

                self.add_feature(
                    df=df,
                    name=acceleration_column,
                    values=pd.Series(
                        self._symbol_relative_acceleration(
                            df,
                            temporal_source,
                            short_window=short_window,
                            long_window=long_window,
                        ),
                        index=df.index,
                    ),
                )

                generated_columns.append(acceleration_column)

        ###########################################################################
        # Register generated features
        ###########################################################################

        self._register_features(*generated_columns)

        return df
