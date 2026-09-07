"""Stable, inference-owned policy and output-schema contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from config.constants import (
    FORECAST_HORIZONS,
    QUANTILES,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from src.core.cache import fingerprint
from src.models.contracts import ModelFamily
from src.refit import ProductionModelKey


FeatureDtypePolicy = Literal["exact", "safe_numeric_cast"]
MissingValuePolicy = Literal["allow", "reject"]
InfinityPolicy = Literal["reject"]
SymbolCompletenessPolicy = Literal["requested_universe", "available_universe"]
DateSelectionPolicy = Literal["latest_common"]
QuantileCrossingMethod = Literal["isotonic_projection"]
RankingTieMethod = Literal["score_desc_symbol_asc"]

RETURN_CLASSIFICATION_TARGET = "Target_ReturnAtLeast10Pct"
DRAWDOWN_CLASSIFICATION_TARGET = "Target_DrawdownAtMost5Pct"


def _names(prefix: str) -> tuple[str, ...]:
    """Return raw, corrected and crossing columns for one quantile target."""
    return (
        *(f"{prefix}RawQ{level}" for level in (10, 50, 90)),
        *(f"{prefix}Q{level}" for level in (10, 50, 90)),
        f"{prefix}QuantileCrossingCorrected",
    )


@dataclass(frozen=True, slots=True)
class DailyInferenceOutputSchema:
    """Canonical wide schema for one row per date, symbol and horizon."""

    schema_version: str = "2"
    identity_columns: tuple[str, ...] = ("Date", "Symbol", "Horizon")
    prediction_columns: tuple[str, ...] = (
        *_names("MaximumReturn"),
        *_names("MaximumDrawdown"),
        *_names("TimeToPeak"),
        "ReturnAtLeast10PctRawProbability",
        "ReturnAtLeast10PctCalibratedProbability",
        "DrawdownAtMost5PctRawProbability",
        "DrawdownAtMost5PctCalibratedProbability",
        "RankingScore",
        "DailyRank",
        "ExpectedReturn",
        "UpsidePotential",
        "DownsideRisk",
        "Uncertainty",
        "SkewnessProxy",
        "RiskAdjustedForecastScore",
    )
    lineage_columns: tuple[str, ...] = (
        "ChampionBundleId",
        "ChampionGeneration",
        "ChampionEventId",
        "FeatureArtifactId",
        "FeatureDataFingerprint",
        "MaximumReturnModelArtifactId",
        "MaximumDrawdownModelArtifactId",
        "TimeToPeakModelArtifactId",
        "ReturnClassifierModelArtifactId",
        "DrawdownClassifierModelArtifactId",
        "RankingModelArtifactId",
        "MaximumReturnFeatureSchemaFingerprint",
        "MaximumDrawdownFeatureSchemaFingerprint",
        "TimeToPeakFeatureSchemaFingerprint",
        "ReturnClassifierFeatureSchemaFingerprint",
        "DrawdownClassifierFeatureSchemaFingerprint",
        "RankingFeatureSchemaFingerprint",
        "InferenceConfigurationFingerprint",
    )

    def __post_init__(self) -> None:
        version = (
            self.schema_version.strip() if isinstance(self.schema_version, str) else ""
        )
        if not version:
            raise ValueError("schema_version must be a non-blank string.")
        groups = (self.identity_columns, self.prediction_columns, self.lineage_columns)
        if any(not isinstance(group, tuple) or not group for group in groups):
            raise TypeError("Output schema column groups must be non-empty tuples.")
        columns = self.columns
        if any(not isinstance(value, str) or not value.strip() for value in columns):
            raise ValueError("Output schema columns must be non-blank strings.")
        if len(columns) != len(set(columns)):
            raise ValueError("Output schema columns must be unique.")
        if self.identity_columns != ("Date", "Symbol", "Horizon"):
            raise ValueError("Daily output identity must be Date, Symbol, Horizon.")
        object.__setattr__(self, "schema_version", version)

    @property
    def columns(self) -> tuple[str, ...]:
        """Return the complete persisted column order."""
        return (*self.identity_columns, *self.prediction_columns, *self.lineage_columns)


@dataclass(frozen=True, slots=True)
class DailyInferenceConfig:
    """Validated policy for champion-pinned daily scoring.

    This contract deliberately owns its horizon, model-coverage and runtime
    policies. It does not depend on ``ProductionRefitConfig`` and therefore
    cannot accidentally acquire training-only behavior.
    """

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    quantiles: tuple[float, ...] = QUANTILES
    quantile_targets: tuple[str, ...] = (
        TARGET_MAX_RETURN,
        TARGET_MAX_DRAWDOWN,
        TARGET_TIME_TO_PEAK,
    )
    classification_targets: tuple[str, ...] = (
        RETURN_CLASSIFICATION_TARGET,
        DRAWDOWN_CLASSIFICATION_TARGET,
    )
    ranking_target: str = TARGET_RELEVANCE
    risk_score_epsilon: float = 1e-8
    feature_dtype_policy: FeatureDtypePolicy = "exact"
    missing_value_policy: MissingValuePolicy = "allow"
    infinity_policy: InfinityPolicy = "reject"
    symbol_completeness_policy: SymbolCompletenessPolicy = "requested_universe"
    date_selection_policy: DateSelectionPolicy = "latest_common"
    quantile_crossing_method: QuantileCrossingMethod = "isotonic_projection"
    ranking_tie_method: RankingTieMethod = "score_desc_symbol_asc"
    strict_feature_isolation: bool = True
    output: DailyInferenceOutputSchema = field(
        default_factory=DailyInferenceOutputSchema
    )

    def __post_init__(self) -> None:
        horizons = tuple(self.horizons)
        if (
            not horizons
            or any(
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
                for value in horizons
            )
            or tuple(sorted(set(horizons))) != horizons
        ):
            raise ValueError(
                "horizons must be unique, positive and strictly increasing."
            )
        quantiles = tuple(float(value) for value in self.quantiles)
        if quantiles != (0.1, 0.5, 0.9):
            raise ValueError("Daily inference requires exactly Q10, Q50 and Q90.")
        self._validate_targets(self.quantile_targets, 3, "quantile_targets")
        self._validate_targets(self.classification_targets, 2, "classification_targets")
        if self.quantile_targets != (
            TARGET_MAX_RETURN,
            TARGET_MAX_DRAWDOWN,
            TARGET_TIME_TO_PEAK,
        ):
            raise ValueError(
                "quantile_targets must use the canonical production order."
            )
        if self.classification_targets != (
            RETURN_CLASSIFICATION_TARGET,
            DRAWDOWN_CLASSIFICATION_TARGET,
        ):
            raise ValueError(
                "classification_targets must use the canonical production order."
            )
        if self.ranking_target != TARGET_RELEVANCE:
            raise ValueError("ranking_target must be Target_Relevance.")
        if (
            not isinstance(self.risk_score_epsilon, (int, float))
            or isinstance(self.risk_score_epsilon, bool)
            or not math.isfinite(float(self.risk_score_epsilon))
            or float(self.risk_score_epsilon) <= 0.0
        ):
            raise ValueError("risk_score_epsilon must be finite and greater than zero.")
        allowed = {
            "feature_dtype_policy": {"exact", "safe_numeric_cast"},
            "missing_value_policy": {"allow", "reject"},
            "infinity_policy": {"reject"},
            "symbol_completeness_policy": {"requested_universe", "available_universe"},
            "date_selection_policy": {"latest_common"},
            "quantile_crossing_method": {"isotonic_projection"},
            "ranking_tie_method": {"score_desc_symbol_asc"},
        }
        for name, choices in allowed.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {sorted(choices)}.")
        if not isinstance(self.strict_feature_isolation, bool):
            raise TypeError("strict_feature_isolation must be boolean.")
        if not isinstance(self.output, DailyInferenceOutputSchema):
            raise TypeError("output must be DailyInferenceOutputSchema.")
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "risk_score_epsilon", float(self.risk_score_epsilon))

    @staticmethod
    def _validate_targets(values: tuple[str, ...], size: int, name: str) -> None:
        if (
            not isinstance(values, tuple)
            or len(values) != size
            or any(not isinstance(value, str) or not value.strip() for value in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"{name} must contain {size} unique non-blank names.")

    @property
    def expected_models_per_horizon(self) -> int:
        """Return the exact 3 + 2 + 1 production coverage requirement."""
        return len(self.quantile_targets) + len(self.classification_targets) + 1

    @property
    def configuration_fingerprint(self) -> str:
        """Return a stable identity for every inference and schema policy."""
        return fingerprint(self)

    def expected_model_keys(self) -> tuple[ProductionModelKey, ...]:
        """Return exact fold-independent model coverage for one champion."""
        keys: list[ProductionModelKey] = []
        for horizon in self.horizons:
            keys.extend(
                ProductionModelKey(
                    family=ModelFamily.QUANTILE,
                    target_name=target,
                    horizon=horizon,
                    quantiles=self.quantiles,
                )
                for target in self.quantile_targets
            )
            keys.extend(
                ProductionModelKey(
                    family=ModelFamily.CLASSIFICATION,
                    target_name=target,
                    horizon=horizon,
                )
                for target in self.classification_targets
            )
            keys.append(
                ProductionModelKey(
                    family=ModelFamily.RANKING,
                    target_name=self.ranking_target,
                    horizon=horizon,
                )
            )
        return tuple(sorted(keys))


__all__ = [
    "DRAWDOWN_CLASSIFICATION_TARGET",
    "DailyInferenceConfig",
    "DailyInferenceOutputSchema",
    "DateSelectionPolicy",
    "FeatureDtypePolicy",
    "InfinityPolicy",
    "MissingValuePolicy",
    "QuantileCrossingMethod",
    "RETURN_CLASSIFICATION_TARGET",
    "RankingTieMethod",
    "SymbolCompletenessPolicy",
]
