"""Route canonical target datasets into Stage A and Stage B training plans."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

from src.core.provenance import configuration_fingerprint
from src.targets import TargetNameSchema

from .configuration import ModelTrainingConfig
from .contracts import (
    ModelFamily,
    ModelKey,
    ModelStage,
    ModelTrainingPlan,
    ModelTrainingSpec,
)
from .dataset_input import ModelDatasetCatalog, ModelDatasetDescriptor


class ModelTargetRouter:
    """Build one complete model plan from validated dataset descriptors."""

    def __init__(self, config: ModelTrainingConfig | None = None) -> None:
        self._uses_default_config = config is None
        self.config = config or ModelTrainingConfig()
        if not isinstance(self.config, ModelTrainingConfig):
            raise TypeError("config must be ModelTrainingConfig.")

    def route(self, catalog: ModelDatasetCatalog) -> ModelTrainingPlan:
        """Require full target coverage and emit deterministic model specs."""
        if not isinstance(catalog, ModelDatasetCatalog):
            raise TypeError("catalog must be ModelDatasetCatalog.")
        configured_maximum = catalog.target_config.relevance_grade_count - 1
        if (
            self._uses_default_config
            and catalog.origin == "artifacts"
            and self.config.ranking.maximum_relevance_grade != configured_maximum
        ):
            self.config = replace(
                self.config,
                ranking=replace(
                    self.config.ranking,
                    maximum_relevance_grade=configured_maximum,
                ),
            )
        self._validate_coverage(catalog)
        specifications = tuple(
            self._specification(descriptor) for descriptor in catalog.datasets.values()
        )
        return ModelTrainingPlan(specifications)

    def _specification(
        self,
        descriptor: ModelDatasetDescriptor,
    ) -> ModelTrainingSpec:
        family = descriptor.family
        if family is ModelFamily.QUANTILE:
            stage = ModelStage.STAGE_A
            quantiles = self.config.quantile.quantiles
            model_config: object = self.config.quantile
        elif family is ModelFamily.CLASSIFICATION:
            stage = ModelStage.STAGE_A
            quantiles = ()
            model_config = self.config.classifier
        elif family is ModelFamily.RANKING:
            stage = ModelStage.STAGE_B
            quantiles = ()
            model_config = self.config.ranking
        else:  # pragma: no cover - guarded by descriptor validation
            raise ValueError(f"Unsupported model family: {family!r}.")
        key = ModelKey(
            stage=stage,
            family=family,
            target_name=descriptor.key.target_name,
            horizon=descriptor.key.horizon,
            fold_id=descriptor.key.fold_id,
            quantiles=quantiles,
        )
        return ModelTrainingSpec(
            key=key,
            dataset_reference=descriptor.reference,
            selection_reference=descriptor.selection_reference,
            dataset_fingerprint=descriptor.dataset_fingerprint,
            configuration_fingerprint=configuration_fingerprint(model_config),
            feature_columns=descriptor.feature_columns,
            model_target_name=descriptor.model_target_name,
            training_cutoff=descriptor.training_cutoff,
        )

    def _validate_coverage(self, catalog: ModelDatasetCatalog) -> None:
        configured_maximum = catalog.target_config.relevance_grade_count - 1
        if self.config.ranking.maximum_relevance_grade != configured_maximum:
            raise ValueError(
                "Ranking maximum_relevance_grade must equal the target "
                f"relevance-grade maximum ({configured_maximum})."
            )
        schema = TargetNameSchema(catalog.target_config)
        expected_targets = set(schema.all_target_columns)
        grouped: dict[tuple[int, int], set[str]] = defaultdict(set)
        folds_by_horizon: dict[int, set[int]] = defaultdict(set)
        for key in catalog.datasets:
            grouped[(key.horizon, key.fold_id)].add(key.target_name)
            folds_by_horizon[key.horizon].add(key.fold_id)
        observed_horizons = tuple(sorted(folds_by_horizon))
        if observed_horizons != catalog.target_config.horizons:
            raise ValueError(
                "Model datasets must cover every configured target horizon."
            )
        for horizon, fold_ids in sorted(folds_by_horizon.items()):
            expected_folds = set(range(max(fold_ids) + 1))
            if fold_ids != expected_folds:
                raise ValueError(
                    f"Horizon {horizon} folds must be contiguous from zero."
                )
            for fold_id in sorted(fold_ids):
                observed = grouped[(horizon, fold_id)]
                if observed != expected_targets:
                    missing = sorted(expected_targets.difference(observed))
                    extra = sorted(observed.difference(expected_targets))
                    raise ValueError(
                        "Incomplete model target coverage for "
                        f"horizon={horizon}, fold={fold_id}; "
                        f"missing={missing}, extra={extra}."
                    )
