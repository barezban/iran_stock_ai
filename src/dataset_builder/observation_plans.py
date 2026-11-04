"""Run-local reuse of validated, target-independent training observations."""
from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from src.core.cache import fingerprint
from src.features.cross_sectional_artifact import VerifiedFeaturePanel
from src.targets import UniverseTargetSet
from src.validation import DatasetBuilderConfig, FeatureTargetJoiner, WalkForwardFold


class NarrowObservationPlans:
    """Keep at most one mature training plan for one pinned input generation.

    Candidate columns and target names do not affect keys-only eligibility.
    All remaining configuration and the complete fold identity do. Sampling and
    ranking eligibility are deliberately applied outside this cache per schema.
    Returned copies isolate callers from the cached table. Instances belong to
    one build invocation, never to a persistent builder or an on-disk cache.
    """

    def __init__(self, panel: VerifiedFeaturePanel, targets: UniverseTargetSet) -> None:
        self.panel = panel
        self.targets = targets
        self._key: str | None = None
        self._training: pd.DataFrame | None = None

    def training(self, config: DatasetBuilderConfig, fold: WalkForwardFold) -> pd.DataFrame:
        """Validate/reconstruct on a miss; return an isolated narrow plan on a hit."""
        if config.drop_rows_with_missing_features:
            raise ValueError("Narrow plans cannot apply feature-dependent missingness.")
        policy = asdict(config)
        policy.pop("feature_columns")
        key = fingerprint({"policy": policy, "fold": fold.data_fingerprint})
        if key != self._key:
            # Release the previous expanding fold before constructing the next.
            self.clear()
            dates = fold.train_dates
            observations = FeatureTargetJoiner(config).join_keys(
                self.panel.read_feature_set(dates, ()).dataframe,
                self.targets, dates=dates,
            )
            training = observations.loc[
                observations["LabelAvailable"]
                & (observations["LabelEndDate"] < fold.validation_dates[0])
            ].reset_index(drop=True)
            self._training = training
            self._key = key
        assert self._training is not None
        return self._training.copy(deep=True)

    def clear(self) -> None:
        """Drop the owned table, including when a build fails or is interrupted."""
        self._training = None
        self._key = None
