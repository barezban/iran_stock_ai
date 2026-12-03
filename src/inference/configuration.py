"""Stable, inference-owned policy and output-schema contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from config.constants import (
    FORECAST_HORIZONS,
    QUANTILES,
    TARGET_MAX_ADVERSE_EXCURSION,
    TARGET_MAX_DRAWDOWN,
    TARGET_MAX_RETURN,
    TARGET_PRE_PEAK_DRAWDOWN,
    TARGET_RELEVANCE,
    TARGET_TIME_TO_PEAK,
)
from src.core.cache import fingerprint
from src.models.contracts import ModelFamily
from src.refit import ProductionModelKey
from src.targets import (
    LEGACY_TARGET_SCHEMA_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TargetConfig,
    TargetNameSchema,
)


FeatureDtypePolicy = Literal["exact", "safe_numeric_cast"]
MissingValuePolicy = Literal["allow", "reject"]
InfinityPolicy = Literal["reject"]
SymbolCompletenessPolicy = Literal["requested_universe", "available_universe"]
DateSelectionPolicy = Literal["latest_common"]
QuantileCrossingMethod = Literal["isotonic_projection"]
RankingTieMethod = Literal["score_desc_symbol_asc"]

RETURN_CLASSIFICATION_TARGET = "Target_ReturnAtLeast10Pct"
DRAWDOWN_CLASSIFICATION_TARGET = "Target_DrawdownAtMost5Pct"
MAX_ADVERSE_EXCURSION_CLASSIFICATION_TARGET = (
    "Target_MaxAdverseExcursionAtMost5Pct"
)


def _names(prefix: str) -> tuple[str, ...]:
    """Return raw, corrected and crossing columns for one quantile target."""
    return (
        *(f"{prefix}RawQ{level}" for level in (10, 50, 90)),
        *(f"{prefix}Q{level}" for level in (10, 50, 90)),
        f"{prefix}QuantileCrossingCorrected",
    )


def _prediction_prefix(target_name: str) -> str:
    """Return the stable wide-output prefix for one canonical target."""
    prefixes = {
        TARGET_MAX_RETURN: "MaximumReturn",
        TARGET_MAX_DRAWDOWN: "MaximumDrawdown",
        TARGET_PRE_PEAK_DRAWDOWN: "PrePeakDrawdown",
        TARGET_MAX_ADVERSE_EXCURSION: "MaximumAdverseExcursion",
        TARGET_TIME_TO_PEAK: "TimeToPeak",
    }
    if target_name in prefixes:
        return prefixes[target_name]
    if target_name.startswith("Target_ReturnAtLeast") or target_name.startswith(
        "Target_DrawdownAtMost"
    ) or target_name.startswith("Target_MaxAdverseExcursionAtMost"):
        return target_name.removeprefix("Target_")
    raise ValueError(f"Unsupported inference target {target_name!r}.")


def _classifier_lineage_prefix(target_name: str) -> str:
    """Return the lineage prefix for one canonical classifier target."""
    if target_name.startswith("Target_ReturnAtLeast"):
        return "ReturnClassifier"
    if target_name.startswith("Target_DrawdownAtMost"):
        return "DrawdownClassifier"
    if target_name.startswith("Target_MaxAdverseExcursionAtMost"):
        return "MaxAdverseExcursionClassifier"
    raise ValueError(f"Unsupported inference classifier {target_name!r}.")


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

    @classmethod
    def from_target_config(cls, target: TargetConfig) -> DailyInferenceOutputSchema:
        """Build the exact wide output schema for one target-schema version."""
        if not isinstance(target, TargetConfig):
            raise TypeError("target must be TargetConfig.")
        columns = TargetNameSchema(target).for_horizon(target.horizons[0])
        quantile_routes = tuple(
            (name, _prediction_prefix(name)) for name in columns.quantile_regression
        )
        classifier_routes = tuple(
            (name, _prediction_prefix(name)) for name in columns.classification
        )
        prediction_columns = (
            *(column for _, prefix in quantile_routes for column in _names(prefix)),
            *(
                column
                for _, prefix in classifier_routes
                for column in (
                    f"{prefix}RawProbability",
                    f"{prefix}CalibratedProbability",
                )
            ),
            "RankingScore",
            "DailyRank",
            "ExpectedReturn",
            "UpsidePotential",
            "DownsideRisk",
            "Uncertainty",
            "SkewnessProxy",
            "RiskAdjustedForecastScore",
        )
        lineage_prefixes = (
            *(prefix for _, prefix in quantile_routes),
            *(_classifier_lineage_prefix(name) for name, _ in classifier_routes),
            "Ranking",
        )
        lineage_columns = (
            "ChampionBundleId",
            "ChampionGeneration",
            "ChampionEventId",
            "FeatureArtifactId",
            "FeatureDataFingerprint",
            *(f"{prefix}ModelArtifactId" for prefix in lineage_prefixes),
            *(
                f"{prefix}FeatureSchemaFingerprint"
                for prefix in lineage_prefixes
            ),
            "InferenceConfigurationFingerprint",
        )
        output_version = {
            LEGACY_TARGET_SCHEMA_VERSION: "2",
            TARGET_SCHEMA_V2_VERSION: "3",
            TARGET_SCHEMA_V3_VERSION: "4",
        }[target.schema_version]
        return cls(
            schema_version=output_version,
            prediction_columns=prediction_columns,
            lineage_columns=lineage_columns,
        )


@dataclass(frozen=True, slots=True)
class DailyInferenceConfig:
    """Validated policy for champion-pinned daily scoring.

    This contract deliberately owns its horizon, model-coverage and runtime
    policies. It does not depend on ``ProductionRefitConfig`` and therefore
    cannot accidentally acquire training-only behavior.
    """

    horizons: tuple[int, ...] = FORECAST_HORIZONS
    quantiles: tuple[float, ...] = QUANTILES
    target_schema_version: str = LEGACY_TARGET_SCHEMA_VERSION
    return_threshold: float = 0.10
    maximum_drawdown_threshold: float = 0.05
    quantile_targets: tuple[str, ...] | None = None
    classification_targets: tuple[str, ...] | None = None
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
    output: DailyInferenceOutputSchema | None = None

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
        version = (
            self.target_schema_version.strip()
            if isinstance(self.target_schema_version, str)
            else ""
        )
        target = TargetConfig(
            horizons=horizons,
            schema_version=version,
            relevance_formula_version=(
                RELEVANCE_FORMULA_V3_VERSION
                if version == TARGET_SCHEMA_V3_VERSION
                else "2"
            ),
            return_threshold=self.return_threshold,
            maximum_drawdown_threshold=self.maximum_drawdown_threshold,
        )
        columns = TargetNameSchema(target).for_horizon(horizons[0])
        quantile_targets = (
            columns.quantile_regression
            if self.quantile_targets is None
            else tuple(self.quantile_targets)
        )
        classification_targets = (
            columns.classification
            if self.classification_targets is None
            else tuple(self.classification_targets)
        )
        self._validate_targets(
            quantile_targets,
            len(columns.quantile_regression),
            "quantile_targets",
        )
        self._validate_targets(
            classification_targets,
            len(columns.classification),
            "classification_targets",
        )
        if quantile_targets != columns.quantile_regression:
            raise ValueError(
                "quantile_targets must use the canonical target-schema order."
            )
        if classification_targets != columns.classification:
            raise ValueError(
                "classification_targets must use the canonical target-schema order."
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
        output = self.output or DailyInferenceOutputSchema.from_target_config(target)
        if not isinstance(output, DailyInferenceOutputSchema):
            raise TypeError("output must be DailyInferenceOutputSchema.")
        if output != DailyInferenceOutputSchema.from_target_config(target):
            raise ValueError(
                "output must match the configured target-schema version."
            )
        object.__setattr__(self, "horizons", horizons)
        object.__setattr__(self, "quantiles", quantiles)
        object.__setattr__(self, "target_schema_version", version)
        object.__setattr__(self, "return_threshold", target.return_threshold)
        object.__setattr__(
            self,
            "maximum_drawdown_threshold",
            target.maximum_drawdown_threshold,
        )
        object.__setattr__(self, "quantile_targets", quantile_targets)
        object.__setattr__(self, "classification_targets", classification_targets)
        object.__setattr__(self, "risk_score_epsilon", float(self.risk_score_epsilon))
        object.__setattr__(self, "output", output)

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
        """Return the versioned production coverage requirement."""
        assert self.quantile_targets is not None
        assert self.classification_targets is not None
        return len(self.quantile_targets) + len(self.classification_targets) + 1

    @property
    def quantile_target_routes(self) -> tuple[tuple[str, str], ...]:
        """Return canonical quantile target and wide-output prefix pairs."""
        assert self.quantile_targets is not None
        return tuple(
            (target, _prediction_prefix(target)) for target in self.quantile_targets
        )

    @property
    def classification_target_routes(self) -> tuple[tuple[str, str], ...]:
        """Return canonical classifier target and wide-output prefix pairs."""
        assert self.classification_targets is not None
        return tuple(
            (target, _prediction_prefix(target))
            for target in self.classification_targets
        )

    def lineage_prefix(self, key: ProductionModelKey) -> str:
        """Return the configured wide lineage prefix for one production key."""
        if not isinstance(key, ProductionModelKey):
            raise TypeError("key must be ProductionModelKey.")
        if key.family is ModelFamily.QUANTILE and key.target_name in dict(
            self.quantile_target_routes
        ):
            return dict(self.quantile_target_routes)[key.target_name]
        if key.family is ModelFamily.CLASSIFICATION and key.target_name in dict(
            self.classification_target_routes
        ):
            return _classifier_lineage_prefix(key.target_name)
        if key.family is ModelFamily.RANKING and key.target_name == self.ranking_target:
            return "Ranking"
        raise ValueError(f"Model key {key.name!r} is outside inference coverage.")

    @classmethod
    def from_target_config(
        cls,
        target: TargetConfig,
        **overrides: object,
    ) -> DailyInferenceConfig:
        """Build inference coverage from an explicit target configuration."""
        if not isinstance(target, TargetConfig):
            raise TypeError("target must be TargetConfig.")
        if any(
            name in overrides
            for name in (
                "horizons",
                "target_schema_version",
                "return_threshold",
                "maximum_drawdown_threshold",
                "quantile_targets",
                "classification_targets",
                "output",
            )
        ):
            raise TypeError("Target-derived inference fields cannot be overridden.")
        columns = TargetNameSchema(target).for_horizon(target.horizons[0])
        return cls(
            horizons=target.horizons,
            target_schema_version=target.schema_version,
            return_threshold=target.return_threshold,
            maximum_drawdown_threshold=target.maximum_drawdown_threshold,
            quantile_targets=columns.quantile_regression,
            classification_targets=columns.classification,
            output=DailyInferenceOutputSchema.from_target_config(target),
            **overrides,
        )

    @property
    def configuration_fingerprint(self) -> str:
        """Return a stable identity for every inference and schema policy."""
        return fingerprint(self)

    def expected_model_keys(self) -> tuple[ProductionModelKey, ...]:
        """Return exact fold-independent model coverage for one champion."""
        keys: list[ProductionModelKey] = []
        assert self.quantile_targets is not None
        assert self.classification_targets is not None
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
    "MAX_ADVERSE_EXCURSION_CLASSIFICATION_TARGET",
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
