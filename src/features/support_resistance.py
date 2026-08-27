"""Causal, cross-stock comparable support and resistance features.

Every level used on row ``t`` is constructed from rows strictly before ``t``.
The generator therefore supports end-of-candle inference without allowing the
current candle to define the same level that it is evaluated against.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
)

from .configuration import (
    SUPPORTED_FLOAT_DTYPES,
    resolve_feature_config,
    validate_common_config,
    validate_non_negative_float,
    validate_non_blank,
    validate_positive_integer,
    validate_windows,
)

from .shared_cache import get_shared_feature_cache, SharedFeatureCache

from . import utils

###############################################################################
# Constants
###############################################################################

EPS = 1e-12

###############################################################################
# Configuration
###############################################################################

@dataclass(frozen=True, slots=True)
class SupportResistanceConfig:
    """Configuration for :class:`SupportResistanceFeatures`.

    ``touch_tolerance`` is a fractional price tolerance (``0.005`` means
    0.5%). Breakout distances are expressed in lagged ATR units.
    """

    enabled: bool = True
    copy: bool = False
    float_dtype: str = "float32"
    strict_range_validation: bool = False
    feature_prefix: str = "SR"

    sr_windows: tuple[int, ...] = (10, 20, 50)
    atr_windows: tuple[int, ...] = (10, 20, 50)

    touch_atr_tolerance: float = 0.25
    touch_price_tolerance: float = 0.005
    touch_decay: float = 0.90
    minimum_touches: int = 2

    breakout_atr_multiplier: float = 0.25
    breakout_volume_feature: str = "VOL_RelativeVolume20"
    breakout_volume_multiplier: float = 1.20
    require_volume_confirmation: bool = True
    breakout_persistence_window: int = 5

    rejection_window: int = 5

    failed_break_window: int = 3

    def __post_init__(self) -> None:

        validate_common_config(self)
        for name in (
            "strict_range_validation",
            "require_volume_confirmation",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")

        try:
            float_dtype = np.dtype(self.float_dtype).name
        except TypeError as cause:
            raise TypeError(
                "float_dtype must identify a NumPy floating dtype."
            ) from cause
        if float_dtype not in SUPPORTED_FLOAT_DTYPES:
            choices = ", ".join(sorted(SUPPORTED_FLOAT_DTYPES))
            raise ValueError(f"float_dtype must be one of: {choices}.")
        object.__setattr__(self, "float_dtype", float_dtype)

        sr_windows = validate_windows("sr_windows", self.sr_windows)
        atr_windows = validate_windows("atr_windows", self.atr_windows)
        missing_atr_windows = set(sr_windows).difference(atr_windows)
        if missing_atr_windows:
            raise ValueError(
                "atr_windows must include every sr_windows horizon; missing "
                f"{sorted(missing_atr_windows)}."
            )
        object.__setattr__(self, "sr_windows", sr_windows)
        object.__setattr__(self, "atr_windows", atr_windows)

        for name in (
            "touch_atr_tolerance",
            "touch_price_tolerance",
            "breakout_atr_multiplier",
        ):
            object.__setattr__(
                self,
                name,
                validate_non_negative_float(name, getattr(self, name)),
            )

        if not isinstance(self.touch_decay, (int, float)) or isinstance(
            self.touch_decay,
            bool,
        ):
            raise TypeError("touch_decay must be numeric.")
        touch_decay = float(self.touch_decay)
        if not np.isfinite(touch_decay) or not 0.0 < touch_decay <= 1.0:
            raise ValueError("touch_decay must be finite and in (0, 1].")
        object.__setattr__(self, "touch_decay", touch_decay)

        for name in (
            "minimum_touches",
            "breakout_persistence_window",
            "rejection_window",
            "failed_break_window",
        ):
            object.__setattr__(
                self,
                name,
                validate_positive_integer(name, getattr(self, name)),
            )

        if not isinstance(self.breakout_volume_multiplier, (int, float)) or isinstance(
            self.breakout_volume_multiplier,
            bool,
        ):
            raise TypeError("breakout_volume_multiplier must be numeric.")
        volume_multiplier = float(self.breakout_volume_multiplier)
        if not np.isfinite(volume_multiplier) or volume_multiplier <= 0.0:
            raise ValueError("breakout_volume_multiplier must be finite and positive.")
        object.__setattr__(
            self,
            "breakout_volume_multiplier",
            volume_multiplier,
        )

        object.__setattr__(
            self,
            "feature_prefix",
            validate_non_blank("feature_prefix", self.feature_prefix),
        )
        object.__setattr__(
            self,
            "breakout_volume_feature",
            validate_non_blank(
                "breakout_volume_feature",
                self.breakout_volume_feature,
            ),
        )

class SupportResistanceFeatures(BaseFeatureGenerator):
    """
    Generate lagged level, breakout, range, and level-quality signals.
    """

    def __init__(
            self, 
            config: SupportResistanceConfig | None = None
    ) -> None:
        
        self._config = resolve_feature_config(config, SupportResistanceConfig)
        
        metadata = FeatureMetadata(
            name="SupportResistanceFeatures",
            category="support_resistance",
            description="Causal support and resistance feature generator.",
            feature_prefix=self._config.feature_prefix,
            dependencies=(
                ("VolumeFeatures",)
                if self._config.require_volume_confirmation
                else ()
            ),
        )
        
        super().__init__(
            metadata=metadata,
            configuration=self._config
        )

    ###########################################################################
    # Public API
    ###########################################################################

    def transform(
        self,
        df: pd.DataFrame,
        context: Optional[FeatureContext] = None,
    ) -> pd.DataFrame:
        """
        Generate all support/resistance features.
        """

        if not self.enabled:
            return df

        source_columns = tuple(df.columns)

        data = self.prepare_frame(df, context)

        external_cache = get_shared_feature_cache(data, context)

        ###################################################################
        # Feature Generation iterations
        ###################################################################

        data = self._atr_features(data, external_cache)

        data = self._structural_levels(data, external_cache)

        data = self._level_dynamics(data, external_cache)

        data = self._distance_proximity_features(data, external_cache)

        data = self._range_structure_features(data, external_cache)

        data = self._level_quality_features(data, external_cache)

        data = self._breakout_features(data, external_cache)

        data = self._sr_intelligence(data)

        data = self.finalize_frame(data, source_columns)
        data = self._remove_internal_infrastructure(data, source_columns)

        return data

    ###########################################################################
    # Utility Helpers
    ###########################################################################

    def _remove_internal_infrastructure(
        self,
        df: pd.DataFrame,
        source_columns: tuple[object, ...],
    ) -> pd.DataFrame:
        """Remove nominal-price infrastructure from the public model matrix."""
        internal_columns = {
            self._feature_column_name("ATR", str(window))
            for window in self._config.atr_windows
        }
        for window in self._config.sr_windows:
            postfix = str(window)
            internal_columns.update(
                {
                    self._feature_column_name("Support", postfix),
                    self._feature_column_name("Resistance", postfix),
                    self._feature_column_name("SupportUpperBand", postfix),
                    self._feature_column_name("ResistanceLowerBand", postfix),
                }
            )

        public = df.drop(
            columns=[column for column in internal_columns if column in df.columns]
        )
        source_set = set(source_columns)
        self.generated_features = [
            column for column in public.columns if column not in source_set
        ]
        return public

    # -------------------------------------------------------------------------
    # Touch / Interaction Helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def _decayed_event_strength(
        events: pd.Series,
        decay: float,
    ) -> pd.Series:
        """
        Compute exponentially decayed historical event strength.

        Parameters
        ----------
        events
            Boolean event series.

        decay
            Decay factor in (0, 1].

            Higher values retain historical evidence for longer.

        Returns
        -------
        pd.Series
            Continuous non-negative event-strength series.

        Notes
        -----
        This intentionally uses a straightforward Python recurrence because
        execution speed is not the primary concern for this module.

        Recurrence
        ----------
            strength[t] =
                decay * strength[t-1] + event[t]
        """

        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1].")

        event_values = pd.to_numeric(events, errors="coerce").to_numpy(
            dtype=np.float64
        )

        result = np.full(
            len(event_values),
            np.nan,
            dtype=np.float64,
        )

        running = 0.0

        for i, event in enumerate(event_values):
            if not np.isfinite(event):
                continue

            running *= decay

            if event > 0.0:
                running += 1.0

            result[i] = running

        return pd.Series(
            result,
            index=events.index,
            dtype="float64",
        )

    @staticmethod
    def _available_flag(
        condition: pd.Series,
        available: pd.Series,
    ) -> pd.Series:
        """Return a numeric event flag while preserving unavailable history."""
        return condition.astype(np.float64).where(available.astype(bool))

    @staticmethod
    def _normalize_range_position(position_symmetric: pd.Series) -> pd.Series:
        """Preserve support/center/resistance anchors in the normalized range."""
        return position_symmetric.clip(lower=-1.0, upper=1.0)

    # -------------------------------------------------------------------------
    # Breakout Persistence Helper
    # -------------------------------------------------------------------------

    @staticmethod
    def _rolling_state_persistence(
        state: pd.Series,
        window: int,
    ) -> pd.Series:
        """
        Measure recent persistence of a boolean state.

        Returns a continuous value in [0, 1].

        Example
        -------
        For window=5:

            state:
            1, 1, 1, 0, 1

            persistence:
            4 / 5 = 0.8
        """

        numeric = pd.to_numeric(state, errors="coerce").astype(np.float64)

        return numeric.rolling(
            window=window,
            min_periods=1,
        ).mean()

    @staticmethod
    def _confirmed_break_state(
        price_state: pd.Series,
        volume_confirmed: pd.Series,
    ) -> pd.Series:
        """Return a causal breakout episode initiated by volume confirmation.

        A price break becomes active when volume confirms it.  Once active, the
        state remains active while price stays beyond the structural boundary,
        even if subsequent candles no longer meet the volume threshold.  Price
        re-entry resets the episode and a later break requires new confirmation.
        """
        price_values = price_state.fillna(False).to_numpy(dtype=bool)
        volume_values = volume_confirmed.fillna(False).to_numpy(dtype=bool)
        active_values = np.zeros(len(price_state), dtype=bool)
        active = False

        for index, price_is_broken in enumerate(price_values):
            if not price_is_broken:
                active = False
            elif active or volume_values[index]:
                active = True
            active_values[index] = active

        return pd.Series(active_values, index=price_state.index, dtype=bool)


    def _volume_confirmation(self, df: pd.DataFrame) -> pd.Series:

        if not self._config.require_volume_confirmation:
            return pd.Series(True, index=df.index, dtype=bool)

        column = self._config.breakout_volume_feature

        if column not in df.columns:
            raise RuntimeError(
                f"Required volume feature {column!r} is missing. Run "
                "VolumeFeatures before SupportResistanceFeatures."
            )

        if not is_numeric_dtype(df[column].dtype):
            raise TypeError(f"Required volume feature {column!r} must be numeric.")

        return df[column].ge(self._config.breakout_volume_multiplier).fillna(False)

    ###########################################################################
    # Iteration 1
    # ATR Infrastructure
    ###########################################################################

    def _atr_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate ATR values required by subsequent S/R feature groups.

        ATR is deliberately created through _add_feature() so subsequent
        iterations can retrieve it through get_feature().

        Generated names
        ---------------
        SR_ATR10
        SR_ATR20
        SR_ATR50

        with the default configuration.
        """

        for window in self._config.atr_windows:

            ###################################################################
            # Wilder-style ATR
            ###################################################################

            atr = (
                cache.true_range
                .ewm(
                    alpha=1.0 / window,
                    adjust=False,
                    min_periods=window,
                )
                .mean()
            )

            ###################################################################
            # Controlled insertion through BaseFeatureGenerator
            ###################################################################

            self._add_feature(
                df=df,
                name="ATR",
                postfix=str(window),
                values=atr,
                normalized=False,
                valid_range=(0.0, None),
            )

        return df

    ###############################################################################
    # Iteration 2
    # Structural Support / Resistance Levels
    ###############################################################################

    def _structural_levels(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Generate causal structural support and resistance levels.

        For every configured support/resistance horizon, generates:

            SR_Support{window}
            SR_Resistance{window}
            SR_SupportUpperBand{window}
            SR_ResistanceLowerBand{window}

        Definitions
        -----------
        Support
            Minimum LOW over the previous `window` completed candles.

        Resistance
            Maximum HIGH over the previous `window` completed candles.

        SupportUpperBand
            Upper boundary of the support interaction zone.

        ResistanceLowerBand
            Lower boundary of the resistance interaction zone.

        Notes
        -----
        The current candle is deliberately excluded using shift(1).

        This is essential because later breakout features compare the
        current candle against support/resistance established BEFORE the
        current candle occurred.

        Touch-zone width combines:

            • ATR-based tolerance
            • percentage-of-level tolerance

        The larger of the two is used, making the zone robust across stocks
        with different prices and volatility regimes.
        """

        for window in self._config.sr_windows:
            #######################################################################
            # 1. Historical support
            #
            # IMPORTANT:
            # shift(1) excludes the current candle.
            #######################################################################

            support = (
                cache.previous_low
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .min()
            )

            #######################################################################
            # 2. Historical resistance
            #######################################################################

            resistance = (
                cache.previous_high
                .rolling(
                    window=window,
                    min_periods=window,
                )
                .max()
            )

            #######################################################################
            # Add raw structural levels
            #######################################################################

            self._add_feature(
                df=df,
                name="Support",
                postfix=str(window),
                values=support,
                normalized=False,
                valid_range=(0.0, None),
            )

            self._add_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
                values=resistance,
                normalized=False,
                valid_range=(0.0, None),
            )

            #######################################################################
            # Retrieve matching ATR from Iteration 1
            #######################################################################

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            #######################################################################
            # 3. ATR-based touch-zone tolerance
            #######################################################################

            atr_tolerance = self._config.touch_atr_tolerance * atr

            #######################################################################
            # 4. Percentage-based tolerance
            #
            # Support and resistance use their respective level as reference.
            #######################################################################

            support_pct_tolerance = self._config.touch_price_tolerance * support.abs()

            resistance_pct_tolerance = (
                self._config.touch_price_tolerance * resistance.abs()
            )

            #######################################################################
            # 5. Effective tolerance
            #
            # We use whichever threshold is larger:
            #
            #     ATR tolerance
            #          OR
            #     percentage tolerance
            #
            # This prevents the interaction band from becoming unrealistically
            # narrow in either low-priced or high-volatility securities.
            #######################################################################

            support_tolerance = pd.concat(
                [
                    atr_tolerance,
                    support_pct_tolerance,
                ],
                axis=1,
            ).max(axis=1)

            resistance_tolerance = pd.concat(
                [
                    atr_tolerance,
                    resistance_pct_tolerance,
                ],
                axis=1,
            ).max(axis=1)

            #######################################################################
            # 6. Support interaction zone
            #
            #                    SupportUpperBand
            #                           |
            #                           v
            #
            #                   -----------------
            #                      support zone
            #                   -----------------
            #
            #                           ^
            #                           |
            #                        Support
            #######################################################################

            support_upper_band = support + support_tolerance

            #######################################################################
            # 7. Resistance interaction zone
            #
            #                       Resistance
            #                           |
            #                           v
            #
            #                   -----------------
            #                    resistance zone
            #                   -----------------
            #
            #                           ^
            #                           |
            #                ResistanceLowerBand
            #######################################################################

            resistance_lower_band = resistance - resistance_tolerance

            #######################################################################
            # Store interaction-zone boundaries
            #######################################################################

            self._add_feature(
                df=df,
                name="SupportUpperBand",
                postfix=str(window),
                values=support_upper_band,
                normalized=False,
                valid_range=(0.0, None),
            )

            self._add_feature(
                df=df,
                name="ResistanceLowerBand",
                postfix=str(window),
                values=resistance_lower_band,
                normalized=False,
                valid_range=(0.0, None),
            )

        return df

    ###############################################################################
    # Iteration 3
    # Structural Level Dynamics
    ###############################################################################

    def _level_dynamics(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Measure how support/resistance structures evolve through time.

        For every configured S/R horizon this iteration generates:

            SR_SupportMigration{window}
            SR_ResistanceMigration{window}

            SR_SupportPersistence{window}
            SR_ResistancePersistence{window}

            SR_StructureMigration{window}
            SR_StructureExpansion{window}

        Interpretation
        --------------
        SupportMigration
            Change in support measured in ATR units.

            Positive:
                support is moving upward.

            Negative:
                support is moving downward.

        ResistanceMigration
            Change in resistance measured in ATR units.

            Positive:
                resistance is moving upward.

            Negative:
                resistance is moving downward.

        SupportPersistence / ResistancePersistence
            How long the corresponding structural level has remained unchanged,
            normalized by its own S/R horizon.

        StructureMigration
            Common directional movement of support and resistance.

            Positive:
                the complete trading structure is migrating upward.

            Negative:
                the structure is migrating downward.

        StructureExpansion
            Relative motion of resistance versus support.

            Positive:
                support/resistance boundaries are moving apart.

            Negative:
                boundaries are converging.

        Notes
        -----
        All migration features are normalized by ATR and smoothly compressed
        to [-1, 1] with tanh(), making them comparable across different stocks.
        """

        for window in self._config.sr_windows:
            #######################################################################
            # Retrieve Iteration 1 / Iteration 2 features using Base API
            #######################################################################

            support = self._get_feature(
                df=df,
                name="Support",
                postfix=str(window),
            )

            resistance = self._get_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
            )

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            #######################################################################
            # ATR denominator
            #
            # Current ATR is acceptable because it contains only information
            # available at candle t.
            #######################################################################

            atr_safe = atr.abs() + EPS
            #######################################################################
            # 1. Support Migration
            #
            # Movement of the structural floor in ATR units.
            #######################################################################

            support_change_atr = support.diff() / atr_safe

            support_migration = utils.signed_tanh(support_change_atr)

            self._add_feature(
                df=df,
                name="SupportMigration",
                postfix=str(window),
                values=support_migration,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 2. Resistance Migration
            #######################################################################

            resistance_change_atr = resistance.diff() / atr_safe

            resistance_migration = utils.signed_tanh(resistance_change_atr)

            self._add_feature(
                df=df,
                name="ResistanceMigration",
                postfix=str(window),
                values=resistance_migration,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 3. Support Persistence
            #
            # Raw age is normalized by the corresponding structural horizon.
            #
            # 1.0 means the level has remained unchanged for at least one entire
            # S/R window.
            #######################################################################

            support_age = utils.unchanged_run_length(support)

            support_persistence = (support_age / float(window)).clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="SupportPersistence",
                postfix=str(window),
                values=support_persistence,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 4. Resistance Persistence
            #######################################################################

            resistance_age = utils.unchanged_run_length(resistance)

            resistance_persistence = (resistance_age / float(window)).clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="ResistancePersistence",
                postfix=str(window),
                values=resistance_persistence,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 5. Structure Migration
            #
            # Common movement of the two boundaries.
            #
            # Both rising:
            #
            #     support      ↑
            #     resistance   ↑
            #
            # => positive structure migration.
            #######################################################################

            structure_migration = (support_migration + resistance_migration) / 2.0

            self._add_feature(
                df=df,
                name="StructureMigration",
                postfix=str(window),
                values=structure_migration,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 6. Structure Expansion
            #
            # Measures relative movement of the upper and lower boundaries.
            #
            # Example:
            #
            # Resistance rising rapidly
            # Support nearly stationary
            #
            #       => positive expansion
            #
            # Resistance falling
            # Support rising
            #
            #       => strong contraction
            #######################################################################

            structure_expansion = (resistance_migration - support_migration) / 2.0

            self._add_feature(
                df=df,
                name="StructureExpansion",
                postfix=str(window),
                values=structure_expansion,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 4
    # Distance and Proximity Features
    ###############################################################################

    def _distance_proximity_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Construct price-to-support/resistance distance and proximity features.

        For every configured structural horizon, generates:

            SR_DistanceToSupport{window}
            SR_DistanceToResistance{window}

            SR_SupportProximity{window}
            SR_ResistanceProximity{window}

            SR_NearestLevelDistance{window}
            SR_LevelSideBias{window}

        Definitions
        -----------
        DistanceToSupport
            ATR-normalized signed distance from close to support.

            Positive:
                close is above support.

            Zero:
                close is at support.

            Negative:
                close is below support.

        DistanceToResistance
            ATR-normalized signed distance from resistance to close.

            Positive:
                close is below resistance.

            Zero:
                close is at resistance.

            Negative:
                close is above resistance.

        SupportProximity
            Continuous score in [0, 1].

            1:
                price is at support.

            Approaches 0:
                price moves farther from support.

        ResistanceProximity
            Equivalent proximity score for resistance.

        NearestLevelDistance
            Absolute distance to the nearest structural boundary,
            measured in ATR units and compressed to [0, 1).

        LevelSideBias
            Directional indication of which structural boundary is closer.

            Positive:
                price is closer to resistance.

            Negative:
                price is closer to support.

            Near zero:
                price is approximately centered between the two boundaries.

        Notes
        -----
        ATR normalization makes the distance features comparable across stocks
        with different price levels and volatility regimes.
        """

        for window in self._config.sr_windows:
            #######################################################################
            # Retrieve required generated features through Base API
            #######################################################################

            support = self._get_feature(
                df=df,
                name="Support",
                postfix=str(window),
            )

            resistance = self._get_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
            )

            support_upper_band = self._get_feature(
                df=df,
                name="SupportUpperBand",
                postfix=str(window),
            )

            resistance_lower_band = self._get_feature(
                df=df,
                name="ResistanceLowerBand",
                postfix=str(window),
            )

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            close = cache.close

            #######################################################################
            # Safe ATR denominator
            #######################################################################

            atr_safe = atr.abs() + EPS

            #######################################################################
            # 1. Signed distance to support
            #
            # Raw units = ATR
            #######################################################################

            distance_support_atr = (close - support) / atr_safe

            #######################################################################
            # Smoothly compress to [-1, 1]
            #
            # Division by 3 keeps roughly:
            #
            # ±1 ATR  -> moderate value
            # ±3 ATR  -> ~0.76
            # large distances -> asymptotically ±1
            #######################################################################

            distance_support = utils.signed_tanh(distance_support_atr, scale=3.0)

            self._add_feature(
                df=df,
                name="DistanceToSupport",
                postfix=str(window),
                values=distance_support,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 2. Signed distance to resistance
            #######################################################################

            distance_resistance_atr = (resistance - close) / atr_safe

            distance_resistance = utils.signed_tanh(distance_resistance_atr, scale=3.0)

            self._add_feature(
                df=df,
                name="DistanceToResistance",
                postfix=str(window),
                values=distance_resistance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 3. Support Proximity
            #
            # Exponential decay is preferable to a hard threshold.
            #
            #       distance = 0 ATR  -> 1.00
            #       distance = 1 ATR  -> 0.37
            #       distance = 2 ATR  -> 0.14
            #
            # Once price breaks below support, absolute distance is used so the
            # score still describes geometric proximity rather than direction.
            #######################################################################

            support_proximity = np.exp(-abs(distance_support_atr))

            self._add_feature(
                df=df,
                name="SupportProximity",
                postfix=str(window),
                values=support_proximity,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 4. Resistance Proximity
            #######################################################################

            resistance_proximity = np.exp(-abs(distance_resistance_atr))

            self._add_feature(
                df=df,
                name="ResistanceProximity",
                postfix=str(window),
                values=resistance_proximity,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 5. Nearest Structural Level Distance
            #
            # First calculate absolute distance to both boundaries in ATR units.
            #######################################################################

            nearest_distance_atr = pd.concat(
                [distance_support_atr.abs(), distance_resistance_atr.abs()],
                axis=1,
            ).min(axis=1)

            #######################################################################
            # Convert [0, +inf) to [0, 1)
            #
            # 0 -> exactly on a structural boundary
            # larger values -> farther from both boundaries
            #######################################################################

            nearest_level_distance = utils.signed_tanh(nearest_distance_atr, scale=3.0)

            self._add_feature(
                df=df,
                name="NearestLevelDistance",
                postfix=str(window),
                values=nearest_level_distance,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 6. Level Side Bias
            #
            # Compare absolute distance to support versus resistance.
            #
            # Positive:
            #     closer to resistance
            #
            # Negative:
            #     closer to support
            #
            # Zero:
            #     approximately centered.
            #######################################################################

            support_abs = abs(distance_support_atr)

            resistance_abs = abs(distance_resistance_atr)

            level_side_bias = (support_abs - resistance_abs) / (
                support_abs + resistance_abs + EPS
            )

            level_side_bias = level_side_bias.clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="LevelSideBias",
                postfix=str(window),
                values=level_side_bias,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # Interaction-zone awareness
            #
            # We deliberately do NOT expose additional boolean features yet.
            #
            # The following quantities will be reused in Iteration 6 for
            # touch/rejection detection:
            #
            #     support_upper_band
            #     resistance_lower_band
            #
            # Retrieving them here validates that Iteration 2 generated the
            # complete structural zone successfully.
            #######################################################################

            _ = support_upper_band
            _ = resistance_lower_band

        return df

    ###############################################################################
    # Iteration 5
    # Range Structure Features
    ###############################################################################

    def _range_structure_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Construct structural range features.

        For every configured support/resistance horizon, generates:

            SR_RangePosition{window}
            SR_RangeWidthATR{window}
            SR_RangeCompression{window}
            SR_RangeAsymmetry{window}
            SR_RangeCenterDistance{window}
            SR_RangeDeformation{window}

        Definitions
        -----------
        RangePosition
            Price position between support and resistance, mapped to [-1, 1].

            -1:
                exactly at support.

             0:
                center of the structural range.

            +1:
                exactly at resistance.

            Values outside the established range are clipped to the nearest
            endpoint. Dedicated breakout-strength features retain penetration
            severity in ATR units.

        RangeWidthATR
            Distance between resistance and support measured in ATR units.

        RangeCompression
            High value indicates a narrow range relative to ATR.

        RangeAsymmetry
            Compares the distance to support versus the distance to resistance.

            Positive:
                more room below than above; price is structurally near resistance.

            Negative:
                more room above than below; price is structurally near support.

        RangeCenterDistance
            Signed ATR-normalized distance from price to the range midpoint.

        RangeDeformation
            Combines structural migration and structural expansion.

            Positive:
                widening / upward structural deformation.

            Negative:
                contracting / downward structural deformation.

        Notes
        -----
        All features are causal because Support and Resistance were created
        exclusively from completed historical candles in Iteration 2.
        """

        for window in self._config.sr_windows:
            #######################################################################
            # Retrieve structural levels
            #######################################################################

            support = self._get_feature(
                df=df,
                name="Support",
                postfix=str(window),
            )

            resistance = self._get_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
            )

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            #######################################################################
            # Retrieve previously generated structural-dynamics features
            #######################################################################

            structure_migration = self._get_feature(
                df=df,
                name="StructureMigration",
                postfix=str(window),
            )

            structure_expansion = self._get_feature(
                df=df,
                name="StructureExpansion",
                postfix=str(window),
            )

            close = cache.close

            atr_safe = atr.abs() + EPS

            #######################################################################
            # Range fundamentals
            #######################################################################

            range_width = resistance - support

            range_width_safe = range_width.abs() + EPS

            range_midpoint = (support + resistance) / 2.0

            #######################################################################
            # 1. Range Position
            #
            # Raw position:
            #
            #     0.0 -> support
            #     0.5 -> middle
            #     1.0 -> resistance
            #
            # Convert to symmetric range:
            #
            #    -1 -> support
            #     0 -> center
            #    +1 -> resistance
            #######################################################################

            position_raw = (close - support) / range_width_safe

            position_symmetric = 2.0 * position_raw - 1.0

            #######################################################################
            # Preserve the documented structural anchors exactly. Breakout
            # penetration is represented separately by ResistanceBreakStrength
            # and SupportBreakStrength.
            #######################################################################

            range_position = self._normalize_range_position(position_symmetric)

            self._add_feature(
                df=df,
                name="RangePosition",
                postfix=str(window),
                values=range_position,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 2. ATR-Normalized Range Width
            #
            # This represents structural width in volatility units.
            #
            # Example:
            #
            # 2 ATR  -> fairly narrow
            # 8 ATR  -> wide structural range
            #######################################################################

            range_width_atr_raw = range_width / atr_safe

            #######################################################################
            # Compress positive unbounded width to [0,1).
            #######################################################################

            range_width_atr = utils.signed_tanh(range_width_atr_raw, scale=5.0)

            self._add_feature(
                df=df,
                name="RangeWidthATR",
                postfix=str(window),
                values=range_width_atr,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 3. Range Compression
            #
            # Compression should be HIGH when range width is SMALL.
            #
            # Exponential decay gives a useful interpretation:
            #
            # narrow ranges       -> close to 1
            # wide ranges         -> close to 0
            #######################################################################

            range_compression = pd.Series(np.exp(-range_width_atr_raw / 5.0))

            range_compression = range_compression.clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="RangeCompression",
                postfix=str(window),
                values=range_compression,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 4. Range Asymmetry
            #
            # Use raw ATR distances rather than already compressed features.
            #######################################################################

            raw_support_distance = (close - support) / atr_safe

            raw_resistance_distance = (resistance - close) / atr_safe

            range_asymmetry = (raw_support_distance - raw_resistance_distance) / (
                abs(raw_support_distance) + abs(raw_resistance_distance) + EPS
            )

            range_asymmetry = range_asymmetry.clip(
                lower=-1.0,
                upper=1.0
            )

            self._add_feature(
                df=df,
                name="RangeAsymmetry",
                postfix=str(window),
                values=range_asymmetry,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 5. Distance from Range Center
            #
            # Unlike RangePosition, this is volatility normalized rather than
            # range-width normalized.
            #######################################################################

            center_distance_atr = (close - range_midpoint) / atr_safe

            center_distance = utils.signed_tanh(center_distance_atr, scale=3.0)

            self._add_feature(
                df=df,
                name="RangeCenterDistance",
                postfix=str(window),
                values=center_distance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

            #######################################################################
            # 6. Range Deformation
            #
            # StructureMigration:
            #     translation of the whole range.
            #
            # StructureExpansion:
            #     widening or contraction.
            #
            # Combining them produces a compact description of how the range is
            # currently changing.
            #######################################################################

            range_deformation = 0.50 * structure_migration + 0.50 * structure_expansion

            range_deformation = range_deformation.clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="RangeDeformation",
                postfix=str(window),
                values=range_deformation,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 6
    # Level Quality and Interaction Features
    ###############################################################################

    def _level_quality_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Measure how strongly price has validated support and resistance.

        For every configured S/R horizon, generates:

            SR_SupportTouch{window}
            SR_ResistanceTouch{window}

            SR_SupportTouchStrength{window}
            SR_ResistanceTouchStrength{window}

            SR_SupportRejection{window}
            SR_ResistanceRejection{window}

            SR_SupportQuality{window}
            SR_ResistanceQuality{window}

            SR_LevelQualityBalance{window}

        Feature interpretation
        ----------------------
        SupportTouch / ResistanceTouch
            Fresh one-candle interaction event.

        TouchStrength
            Recency-weighted historical validation.

        Rejection
            Measures whether price touched a level but closed away from it.

        Quality
            Composite reliability score using touch history,
            persistence and rejection.

        LevelQualityBalance
            Directional balance:

                +1 -> stronger support than resistance
                 0 -> similar quality
                -1 -> stronger resistance than support
        """

        for window in self._config.sr_windows:
            #######################################################################
            # Retrieve structural features
            #######################################################################

            support = self._get_feature(
                df=df,
                name="Support",
                postfix=str(window),
            )

            resistance = self._get_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
            )

            support_upper_band = self._get_feature(
                df=df,
                name="SupportUpperBand",
                postfix=str(window),
            )

            resistance_lower_band = self._get_feature(
                df=df,
                name="ResistanceLowerBand",
                postfix=str(window),
            )

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            support_persistence = self._get_feature(
                df=df,
                name="SupportPersistence",
                postfix=str(window),
            )

            resistance_persistence = self._get_feature(
                df=df,
                name="ResistancePersistence",
                postfix=str(window),
            )

            #######################################################################
            # Raw market values
            #######################################################################

            high = cache.high
            low = cache.low
            close = cache.close

            atr_safe = atr.abs() + EPS
            level_available = (
                support.notna()
                & resistance.notna()
                & support_upper_band.notna()
                & resistance_lower_band.notna()
                & atr.notna()
            )

            #######################################################################
            # 1. Support touch zone
            #
            # A support interaction occurs when LOW enters the support zone
            # but price has not penetrated substantially below support.
            #######################################################################

            support_zone_touch = (low <= support_upper_band) & (high >= support)

            #######################################################################
            # 2. Resistance touch zone
            #######################################################################

            resistance_zone_touch = (high >= resistance_lower_band) & (
                low <= resistance
            )

            #######################################################################
            # Convert persistent interaction states into fresh events
            #######################################################################

            support_touch_event = utils.fresh_event(support_zone_touch)

            resistance_touch_event = utils.fresh_event(resistance_zone_touch)

            support_touch_event_available = self._available_flag(
                support_touch_event,
                level_available,
            )
            resistance_touch_event_available = self._available_flag(
                resistance_touch_event,
                level_available,
            )

            #######################################################################
            # Add fresh binary touch events
            #######################################################################

            self._add_feature(
                df=df,
                name="SupportTouch",
                postfix=str(window),
                values=support_touch_event_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            self._add_feature(
                df=df,
                name="ResistanceTouch",
                postfix=str(window),
                values=resistance_touch_event_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 3. Recency-weighted touch strength
            #######################################################################

            support_touch_raw = self._decayed_event_strength(
                support_touch_event_available,
                self._config.touch_decay,
            )

            resistance_touch_raw = self._decayed_event_strength(
                resistance_touch_event_available,
                self._config.touch_decay,
            )

            #######################################################################
            # Convert unbounded decayed counts to [0, 1).
            #
            # minimum_touches controls approximately how quickly strength becomes
            # significant.
            #######################################################################

            touch_scale = max(
                float(self._config.minimum_touches),
                1.0,
            )

            support_touch_strength = 1.0 - np.exp(-support_touch_raw / touch_scale)

            resistance_touch_strength = 1.0 - np.exp(
                -resistance_touch_raw / touch_scale
            )

            self._add_feature(
                df=df,
                name="SupportTouchStrength",
                postfix=str(window),
                values=support_touch_strength,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            self._add_feature(
                df=df,
                name="ResistanceTouchStrength",
                postfix=str(window),
                values=resistance_touch_strength,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 4. Support Rejection
            #
            # If price touches support and then closes significantly above the
            # support level, that is evidence that buyers defended the level.
            #
            # Rejection magnitude is measured in ATR units.
            #######################################################################

            support_rejection_raw = (close - support) / atr_safe

            support_rejection_raw = support_rejection_raw.where(
                support_zone_touch,
                0.0,
            ).clip(lower=0.0)

            support_rejection_raw = support_rejection_raw.rolling(
                window=self._config.rejection_window,
                min_periods=1,
            ).max().where(level_available)

            support_rejection = utils.signed_tanh(support_rejection_raw)

            self._add_feature(
                df=df,
                name="SupportRejection",
                postfix=str(window),
                values=support_rejection,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 5. Resistance Rejection
            #
            # Touching resistance and closing below the level indicates
            # rejection by sellers.
            #######################################################################

            resistance_rejection_raw = (resistance - close) / atr_safe

            resistance_rejection_raw = resistance_rejection_raw.where(
                resistance_zone_touch,
                0.0,
            ).clip(lower=0.0)

            resistance_rejection_raw = resistance_rejection_raw.rolling(
                window=self._config.rejection_window,
                min_periods=1,
            ).max().where(level_available)

            resistance_rejection = utils.signed_tanh(resistance_rejection_raw)

            self._add_feature(
                df=df,
                name="ResistanceRejection",
                postfix=str(window),
                values=resistance_rejection,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 6. Support Quality
            #
            # Components:
            #
            # 45% recency-weighted touch history
            # 30% structural persistence
            # 25% current rejection evidence
            #######################################################################

            support_quality = (
                0.45 * support_touch_strength
                + 0.30 * support_persistence
                + 0.25 * support_rejection
            )

            support_quality = support_quality.clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="SupportQuality",
                postfix=str(window),
                values=support_quality,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 7. Resistance Quality
            #######################################################################

            resistance_quality = (
                0.45 * resistance_touch_strength
                + 0.30 * resistance_persistence
                + 0.25 * resistance_rejection
            )

            resistance_quality = resistance_quality.clip(
                lower=0.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="ResistanceQuality",
                postfix=str(window),
                values=resistance_quality,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 8. Level Quality Balance
            #
            # Normalized directional comparison.
            #######################################################################

            quality_balance = (support_quality - resistance_quality) / (
                support_quality + resistance_quality + EPS
            )

            quality_balance = quality_balance.clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="LevelQualityBalance",
                postfix=str(window),
                values=quality_balance,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 7
    # Breakout / Breakdown Features
    ###############################################################################

    def _breakout_features(
        self,
        df: pd.DataFrame,
        cache: SharedFeatureCache,
    ) -> pd.DataFrame:
        """
        Construct confirmed breakout and breakdown features.

        For every configured S/R horizon, generates:

            SR_BreakAboveResistance{window}
            SR_BreakBelowSupport{window}

            SR_ResistanceBreakStrength{window}
            SR_SupportBreakStrength{window}

            SR_BullBreakPersistence{window}
            SR_BearBreakPersistence{window}

            SR_FailedBreakout{window}
            SR_FailedBreakdown{window}

            SR_BreakoutQuality{window}

        Confirmation Logic
        ------------------
        Bullish breakout requires:

            Close >
                Resistance
                + breakout_atr_multiplier * ATR

        Bearish breakdown requires:

            Close <
                Support
                - breakout_atr_multiplier * ATR

        If volume confirmation is enabled, the configured external relative-volume
        feature must also exceed breakout_volume_multiplier.

        Notes
        -----
        Structural support and resistance were generated from prior completed
        candles only, so comparing the current close against them remains causal.
        """

        ###########################################################################
        # External volume confirmation
        ###########################################################################

        volume_confirmed = self._volume_confirmation(df)
        volume_available = (
            df[self._config.breakout_volume_feature].notna()
            if self._config.require_volume_confirmation
            else pd.Series(True, index=df.index, dtype=bool)
        )

        ###########################################################################
        # Process each structural horizon
        ###########################################################################

        for window in self._config.sr_windows:
            #######################################################################
            # Retrieve required generated features
            #######################################################################

            support = self._get_feature(
                df=df,
                name="Support",
                postfix=str(window),
            )

            resistance = self._get_feature(
                df=df,
                name="Resistance",
                postfix=str(window),
            )

            support_upper_band = self._get_feature(
                df=df,
                name="SupportUpperBand",
                postfix=str(window),
            )

            resistance_lower_band = self._get_feature(
                df=df,
                name="ResistanceLowerBand",
                postfix=str(window),
            )

            atr = self._get_feature(
                df=df,
                name="ATR",
                postfix=str(window),
            )

            support_quality = self._get_feature(
                df=df,
                name="SupportQuality",
                postfix=str(window),
            )

            resistance_quality = self._get_feature(
                df=df,
                name="ResistanceQuality",
                postfix=str(window),
            )

            range_compression = self._get_feature(
                df=df,
                name="RangeCompression",
                postfix=str(window),
            )

            #######################################################################
            # Market values
            #######################################################################

            close = cache.close

            atr_safe = atr.abs() + EPS

            threshold = self._config.breakout_atr_multiplier * atr
            break_inputs_available = (
                support.notna()
                & resistance.notna()
                & support_upper_band.notna()
                & resistance_lower_band.notna()
                & atr.notna()
                & volume_available
            )

            #######################################################################
            # 1. Price-confirmed breakout state
            #######################################################################

            bullish_price_state = close > (resistance + threshold)

            bearish_price_state = close < (support - threshold)

            #######################################################################
            # 2. Price + volume confirmation
            #######################################################################

            bullish_confirmed_state = self._confirmed_break_state(
                bullish_price_state,
                volume_confirmed,
            )

            bearish_confirmed_state = self._confirmed_break_state(
                bearish_price_state,
                volume_confirmed,
            )

            #######################################################################
            # 3. Fresh breakout events
            #######################################################################

            bullish_event = utils.fresh_event(bullish_confirmed_state)

            bearish_event = utils.fresh_event(bearish_confirmed_state)

            bullish_event_available = self._available_flag(
                bullish_event,
                break_inputs_available,
            )
            bearish_event_available = self._available_flag(
                bearish_event,
                break_inputs_available,
            )
            bullish_state_available = self._available_flag(
                bullish_confirmed_state,
                break_inputs_available,
            )
            bearish_state_available = self._available_flag(
                bearish_confirmed_state,
                break_inputs_available,
            )

            self._add_feature(
                df=df,
                name="BreakAboveResistance",
                postfix=str(window),
                values=bullish_event_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            self._add_feature(
                df=df,
                name="BreakBelowSupport",
                postfix=str(window),
                values=bearish_event_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 4. Continuous bullish breakout strength
            #
            # Strength remains active after the initial breakout event as long as
            # price remains beyond resistance.
            #######################################################################

            bullish_strength_raw = (close - resistance) / atr_safe

            bullish_strength_raw = bullish_strength_raw.where(
                bullish_confirmed_state,
                0.0,
            ).clip(lower=0.0).where(break_inputs_available)

            bullish_strength = utils.signed_tanh(bullish_strength_raw, scale=2.0)

            self._add_feature(
                df=df,
                name="ResistanceBreakStrength",
                postfix=str(window),
                values=bullish_strength,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 5. Continuous bearish breakdown strength
            #######################################################################

            bearish_strength_raw = (support - close) / atr_safe

            bearish_strength_raw = bearish_strength_raw.where(
                bearish_confirmed_state,
                0.0,
            ).clip(lower=0.0).where(break_inputs_available)

            bearish_strength = utils.signed_tanh(bearish_strength_raw, scale=2.0)

            self._add_feature(
                df=df,
                name="SupportBreakStrength",
                postfix=str(window),
                values=bearish_strength,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 6. Breakout persistence
            #
            # Persistence is based on price state rather than fresh event state.
            #######################################################################

            bullish_persistence = self._rolling_state_persistence(
                bullish_state_available,
                window=(self._config.breakout_persistence_window),
            )

            bearish_persistence = self._rolling_state_persistence(
                bearish_state_available,
                window=(self._config.breakout_persistence_window),
            )

            self._add_feature(
                df=df,
                name="BullBreakPersistence",
                postfix=str(window),
                values=bullish_persistence,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            self._add_feature(
                df=df,
                name="BearBreakPersistence",
                postfix=str(window),
                values=bearish_persistence,
                normalized=True,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 7. Failed bullish breakout
            #
            # Detect whether a bullish breakout occurred recently but price has
            # re-entered below the resistance interaction zone.
            #######################################################################

            recent_bullish_break = (
                bullish_event.astype(np.int8)
                .rolling(
                    window=self._config.failed_break_window,
                    min_periods=1,
                )
                .max()
                .shift(1)
                .fillna(0)
                .astype(bool)
            )

            failed_breakout = recent_bullish_break & (close < resistance_lower_band)
            failed_breakout_available = self._available_flag(
                failed_breakout,
                break_inputs_available,
            )

            self._add_feature(
                df=df,
                name="FailedBreakout",
                postfix=str(window),
                values=failed_breakout_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # 8. Failed bearish breakdown
            #
            # Breakdown occurred recently but price reclaimed support.
            #######################################################################

            recent_bearish_break = (
                bearish_event.astype(np.int8)
                .rolling(
                    window=self._config.failed_break_window,
                    min_periods=1,
                )
                .max()
                .shift(1)
                .fillna(0)
                .astype(bool)
            )

            failed_breakdown = recent_bearish_break & (close > support_upper_band)
            failed_breakdown_available = self._available_flag(
                failed_breakdown,
                break_inputs_available,
            )

            self._add_feature(
                df=df,
                name="FailedBreakdown",
                postfix=str(window),
                values=failed_breakdown_available,
                normalized=False,
                valid_range=(0.0, 1.0),
            )

            #######################################################################
            # Retrieve generated features
            #######################################################################

            bullish_strength = self._get_feature(
                df=df,
                name="ResistanceBreakStrength",
                postfix=str(window),
            )

            bearish_strength = self._get_feature(
                df=df,
                name="SupportBreakStrength",
                postfix=str(window),
            )

            bullish_persistence = self._get_feature(
                df=df,
                name="BullBreakPersistence",
                postfix=str(window),
            )

            bearish_persistence = self._get_feature(
                df=df,
                name="BearBreakPersistence",
                postfix=str(window),
            )

            #######################################################################
            # 9. Breakout Quality
            #
            # Signed feature:
            #
            # positive -> high-quality bullish breakout
            # negative -> high-quality bearish breakdown
            #
            # Components:
            #
            # 35% penetration strength
            # 25% persistence
            # 20% previous level quality
            # 20% prior range compression
            #######################################################################

            bullish_quality = (
                0.35 * bullish_strength
                + 0.25 * bullish_persistence
                + 0.20 * resistance_quality
                + 0.20 * range_compression
            )

            bearish_quality = (
                0.35 * bearish_strength
                + 0.25 * bearish_persistence
                + 0.20 * support_quality
                + 0.20 * range_compression
            )

            #######################################################################
            # Only activate quality when the corresponding breakout state exists.
            #######################################################################

            bullish_quality = bullish_quality.where(
                bullish_confirmed_state,
                0.0,
            ).where(break_inputs_available)

            bearish_quality = bearish_quality.where(
                bearish_confirmed_state,
                0.0,
            ).where(break_inputs_available)

            breakout_quality = bullish_quality - bearish_quality

            breakout_quality = breakout_quality.clip(
                lower=-1.0,
                upper=1.0,
            )

            self._add_feature(
                df=df,
                name="BreakoutQuality",
                postfix=str(window),
                values=breakout_quality,
                normalized=True,
                valid_range=(-1.0, 1.0),
            )

        return df

    ###############################################################################
    # Iteration 8
    # Support / Resistance Intelligence
    ###############################################################################

    def _sr_intelligence(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Construct high-level multi-horizon support/resistance intelligence.

        Generated Features
        ------------------
        SR_StructuralBias

            Overall directional position of price within the
            multi-horizon support/resistance structure.

            Range
            -----
            [-1, +1]

            Positive:
                bullish / upper-range structural bias.

            Negative:
                bearish / lower-range structural bias.


        SR_SupportDominance

            Relative strength of support compared with resistance.

            Range
            -----
            [-1, +1]

            Positive:
                support is stronger.

            Negative:
                resistance is stronger.


        SR_BreakoutPressure

            Net directional breakout pressure across all horizons.

            Positive:
                bullish breakout pressure.

            Negative:
                bearish breakdown pressure.


        SR_FailedBreakBias

            Directional information extracted from failed breakouts.

            Positive:
                failed bearish breakdowns dominate
                -> potentially bullish reclaim behavior.

            Negative:
                failed bullish breakouts dominate
                -> potentially bearish rejection behavior.


        SR_StructureConfidence

            Confidence that the observed support/resistance structure
            is meaningful and consistently validated.

            Range
            -----
            [0, 1]


        SR_EntrySetupScore

            High-level score describing whether the current S/R geometry
            is favorable for a potential long entry.

            Range
            -----
            [-1, +1]


        SR_CompositeScore

            Final directional summary of the complete support/resistance
            subsystem.

            Range
            -----
            [-1, +1]


        Notes
        -----
        This iteration does not calculate support/resistance levels again.

        It retrieves all previously generated features through
        BaseFeatureGenerator._get_feature(), keeping feature construction
        centralized through the modified BaseFeatureGenerator API.
        """

        windows = self._config.sr_windows

        if not windows:
            raise RuntimeError("Support/resistance windows cannot be empty.")

        ###########################################################################
        # Containers for multi-horizon signals
        ###########################################################################

        range_positions: list[pd.Series] = []

        structure_migrations: list[pd.Series] = []

        structure_expansions: list[pd.Series] = []

        support_qualities: list[pd.Series] = []

        resistance_qualities: list[pd.Series] = []

        quality_balances: list[pd.Series] = []

        range_compressions: list[pd.Series] = []

        support_proximities: list[pd.Series] = []

        resistance_proximities: list[pd.Series] = []

        nearest_level_distances: list[pd.Series] = []

        breakout_qualities: list[pd.Series] = []

        bullish_break_strengths: list[pd.Series] = []

        bearish_break_strengths: list[pd.Series] = []

        bullish_persistences: list[pd.Series] = []

        bearish_persistences: list[pd.Series] = []

        failed_breakouts: list[pd.Series] = []

        failed_breakdowns: list[pd.Series] = []

        ###########################################################################
        # Retrieve all horizon-level features
        ###########################################################################

        for window in windows:
            postfix = str(window)

            range_positions.append(
                self._get_feature(
                    df=df,
                    name="RangePosition",
                    postfix=postfix,
                )
            )

            structure_migrations.append(
                self._get_feature(
                    df=df,
                    name="StructureMigration",
                    postfix=postfix,
                )
            )

            structure_expansions.append(
                self._get_feature(
                    df=df,
                    name="StructureExpansion",
                    postfix=postfix,
                )
            )

            support_qualities.append(
                self._get_feature(
                    df=df,
                    name="SupportQuality",
                    postfix=postfix,
                )
            )

            resistance_qualities.append(
                self._get_feature(
                    df=df,
                    name="ResistanceQuality",
                    postfix=postfix,
                )
            )

            quality_balances.append(
                self._get_feature(
                    df=df,
                    name="LevelQualityBalance",
                    postfix=postfix,
                )
            )

            range_compressions.append(
                self._get_feature(
                    df=df,
                    name="RangeCompression",
                    postfix=postfix,
                )
            )

            support_proximities.append(
                self._get_feature(
                    df=df,
                    name="SupportProximity",
                    postfix=postfix,
                )
            )

            resistance_proximities.append(
                self._get_feature(
                    df=df,
                    name="ResistanceProximity",
                    postfix=postfix,
                )
            )

            nearest_level_distances.append(
                self._get_feature(
                    df=df,
                    name="NearestLevelDistance",
                    postfix=postfix,
                )
            )

            breakout_qualities.append(
                self._get_feature(
                    df=df,
                    name="BreakoutQuality",
                    postfix=postfix,
                )
            )

            bullish_break_strengths.append(
                self._get_feature(
                    df=df,
                    name="ResistanceBreakStrength",
                    postfix=postfix,
                )
            )

            bearish_break_strengths.append(
                self._get_feature(
                    df=df,
                    name="SupportBreakStrength",
                    postfix=postfix,
                )
            )

            bullish_persistences.append(
                self._get_feature(
                    df=df,
                    name="BullBreakPersistence",
                    postfix=postfix,
                )
            )

            bearish_persistences.append(
                self._get_feature(
                    df=df,
                    name="BearBreakPersistence",
                    postfix=postfix,
                )
            )

            failed_breakouts.append(
                self._get_feature(
                    df=df,
                    name="FailedBreakout",
                    postfix=postfix,
                )
            )

            failed_breakdowns.append(
                self._get_feature(
                    df=df,
                    name="FailedBreakdown",
                    postfix=postfix,
                )
            )

        ###########################################################################
        # Helper for cross-horizon aggregation
        ###########################################################################

        def horizon_mean(
            features: list[pd.Series],
        ) -> pd.Series:
            """
            Mean across configured structural horizons.

            The aggregate remains unavailable until every configured horizon
            is observable, keeping one stable feature definition throughout
            the sample rather than changing the number of components during
            warm-up.
            """

            matrix = pd.concat(
                features,
                axis=1,
            )
            return matrix.mean(axis=1).where(matrix.notna().all(axis=1))

        ###########################################################################
        # Aggregate basic structures
        ###########################################################################

        mean_position = horizon_mean(range_positions)

        mean_migration = horizon_mean(structure_migrations)

        mean_expansion = horizon_mean(structure_expansions)

        mean_support_quality = horizon_mean(support_qualities)

        mean_resistance_quality = horizon_mean(resistance_qualities)

        mean_quality_balance = horizon_mean(quality_balances)

        mean_compression = horizon_mean(range_compressions)

        mean_support_proximity = horizon_mean(support_proximities)

        mean_nearest_distance = horizon_mean(nearest_level_distances)

        mean_breakout_quality = horizon_mean(breakout_qualities)

        mean_bull_strength = horizon_mean(bullish_break_strengths)

        mean_bear_strength = horizon_mean(bearish_break_strengths)

        mean_bull_persistence = horizon_mean(bullish_persistences)

        mean_bear_persistence = horizon_mean(bearish_persistences)

        mean_failed_breakout = horizon_mean(failed_breakouts)

        mean_failed_breakdown = horizon_mean(failed_breakdowns)

        ###########################################################################
        # 1. Structural Bias
        #
        # Combines:
        #
        # • position inside S/R ranges
        # • migration direction
        # • structural expansion
        #
        # This answers:
        #
        # "Is the complete market structure moving upward or downward?"
        ###########################################################################

        structural_bias = (
            0.50 * mean_position + 0.35 * mean_migration + 0.15 * mean_expansion
        )

        structural_bias = utils.signed_tanh(structural_bias)

        self._add_feature(
            df=df,
            name="StructuralBias",
            values=structural_bias,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 2. Support Dominance
        #
        # Positive:
        #     support quality dominates resistance quality.
        #
        # Negative:
        #     resistance dominates.
        ###########################################################################

        support_dominance_direct = (mean_support_quality - mean_resistance_quality) / (
            mean_support_quality + mean_resistance_quality + EPS
        )

        ###########################################################################
        # Combine with previously calculated LevelQualityBalance.
        ###########################################################################

        support_dominance = (
            0.60 * support_dominance_direct + 0.40 * mean_quality_balance
        )

        support_dominance = support_dominance.clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df=df,
            name="SupportDominance",
            values=support_dominance,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 3. Breakout Pressure
        #
        # Combines:
        #
        # • breakout quality
        # • penetration strength
        # • persistence
        #
        # Bullish pressure contributes positively.
        # Bearish pressure contributes negatively.
        ###########################################################################

        strength_balance = mean_bull_strength - mean_bear_strength

        persistence_balance = mean_bull_persistence - mean_bear_persistence

        breakout_pressure = (
            0.50 * mean_breakout_quality
            + 0.30 * strength_balance
            + 0.20 * persistence_balance
        )

        breakout_pressure = utils.signed_tanh(breakout_pressure)

        self._add_feature(
            df=df,
            name="BreakoutPressure",
            values=breakout_pressure,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 4. Failed Break Bias
        #
        # Failed bearish breakdown:
        #
        #     price broke below support
        #     but reclaimed it
        #
        # -> bullish evidence.
        #
        # Failed bullish breakout:
        #
        #     price broke resistance
        #     but fell back inside
        #
        # -> bearish evidence.
        ###########################################################################

        failed_break_bias = mean_failed_breakdown - mean_failed_breakout

        failed_break_bias = failed_break_bias.clip(
            lower=-1.0,
            upper=1.0,
        )

        self._add_feature(
            df=df,
            name="FailedBreakBias",
            values=failed_break_bias,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 5. Structure Confidence
        #
        # High confidence requires:
        #
        # • validated support/resistance
        # • persistence across structural horizons
        # • closeness to meaningful structural levels
        # • agreement across horizons
        ###########################################################################

        mean_level_quality = (mean_support_quality + mean_resistance_quality) / 2.0

        ###########################################################################
        # Near-level confidence:
        #
        # NearestLevelDistance:
        #     0 -> at level
        #     1 -> far from level
        #
        # Convert to confidence.
        ###########################################################################

        near_level_confidence = (1.0 - mean_nearest_distance).clip(
            lower=0.0,
            upper=1.0,
        )

        ###########################################################################
        # Cross-horizon agreement
        #
        # If RangePosition across all horizons agrees closely,
        # structural confidence should be higher.
        ###########################################################################

        position_matrix = pd.concat(
            range_positions,
            axis=1,
        )

        position_dispersion = position_matrix.std(
            axis=1,
            ddof=0,
        ).where(position_matrix.notna().all(axis=1))

        horizon_agreement = (1.0 - position_dispersion).clip(
            lower=0.0,
            upper=1.0,
        )

        structure_confidence = (
            0.45 * mean_level_quality
            + 0.30 * horizon_agreement
            + 0.25 * near_level_confidence
        )

        structure_confidence = structure_confidence.clip(
            lower=0.0,
            upper=1.0,
        )

        self._add_feature(
            df=df,
            name="StructureConfidence",
            values=structure_confidence,
            normalized=True,
            valid_range=(0.0, 1.0),
        )

        ###########################################################################
        # 6. Entry Setup Score
        #
        # This is specifically oriented toward LONG-entry quality.
        #
        # A favorable long setup usually has:
        #
        # • strong support
        # • price reasonably close to support
        # • positive structural bias
        # • compression that may precede expansion
        # • positive breakout / reclaim evidence
        ###########################################################################

        ###########################################################################
        # Support-side opportunity
        #
        # High when price is close to support AND support is high quality.
        ###########################################################################

        support_opportunity = mean_support_proximity * mean_support_quality

        ###########################################################################
        # Compression is useful only when directional context is not strongly
        # bearish, so combine it with structural bias.
        ###########################################################################

        compression_setup = mean_compression * (0.5 + 0.5 * structural_bias)

        entry_setup = (
            0.30 * support_opportunity
            + 0.20 * support_dominance
            + 0.20 * structural_bias
            + 0.15 * breakout_pressure
            + 0.10 * failed_break_bias
            + 0.05 * compression_setup
        )

        ###########################################################################
        # Confidence modulation
        #
        # Weak structural evidence should reduce the magnitude of the setup score.
        ###########################################################################

        entry_setup = entry_setup * (0.50 + 0.50 * structure_confidence)

        entry_setup = utils.signed_tanh(entry_setup)

        self._add_feature(
            df=df,
            name="EntrySetupScore",
            values=entry_setup,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        ###########################################################################
        # 7. Final Composite S/R Score
        #
        # Unlike EntrySetupScore, this is not explicitly entry-oriented.
        # It is the overall directional summary of the S/R subsystem.
        ###########################################################################

        composite = (
            0.30 * structural_bias
            + 0.20 * support_dominance
            + 0.25 * breakout_pressure
            + 0.10 * failed_break_bias
            + 0.15 * mean_quality_balance
        )

        ###########################################################################
        # Structural confidence scales conviction, but does not change direction.
        ###########################################################################

        composite = composite * (0.50 + 0.50 * structure_confidence)

        composite = utils.signed_tanh(composite)

        self._add_feature(
            df=df,
            name="CompositeScore",
            values=composite,
            normalized=True,
            valid_range=(-1.0, 1.0),
        )

        return df
