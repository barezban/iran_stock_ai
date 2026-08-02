from __future__ import annotations

import logging
from time import perf_counter
from typing import Optional

import pandas as pd

from config.feature_registry import DEFAULT_FEATURE_SETTINGS, FeatureSettings
from src.core.exceptions import FeatureGenerationError
from config.constants import (
    OPEN,
    HIGH,
    LOW,
    CLOSE,
)

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureSet
)
from .registry import FeatureRegistry

class FeaturePipeline:
    """
    Sequential feature engineering pipeline.

    The pipeline owns the FeatureSet.

    Feature generators only modify the DataFrame.
    The pipeline automatically detects newly-created
    feature columns and updates FeatureSet.feature_groups.

    Example
    -------

    pipeline = FeaturePipeline()

    pipeline.add(
        PriceActionFeatures()
    )

    pipeline.add(
        VolumeFeatures()
    )

    df = pipeline.transform(df)
    """

    def __init__(
        self,
        context: Optional[FeatureContext] = None,
        logger: Optional[logging.Logger] = None,
        feature_settings: FeatureSettings = DEFAULT_FEATURE_SETTINGS,
    ):

        self.registry = FeatureRegistry(settings=feature_settings)

        self.context = (
            context
            if context is not None
            else FeatureContext()
        )

        self.logger = logger

    # ------------------------------------------------

    def add(
        self,
        feature: BaseFeatureGenerator,
    ) -> None:

        self.registry.register(feature)

    # ------------------------------------------------

    def remove(
        self,
        name: str
    ) -> None:

        self.registry.unregister(name)

    # ------------------------------------------------

    def clear(self) -> None:

        self.registry.clear()

    # ------------------------------------------------

    def transform(
        self,
        df: pd.DataFrame,
    ) -> FeatureSet:
        """
        Generate all configured feature groups.

        Returns
        -------
        FeatureSet
        """

        self._validate(df)

        feature_set = FeatureSet(dataframe=df.copy())

        for generator in self.registry:

            start = perf_counter()

            if self.logger:

                self.logger.info(
                    "Generating feature group: %s",
                    generator.name,
                )

            try:
                feature_set.dataframe = generator.transform(
                    feature_set.dataframe,
                    self.context,
                )
            except FeatureGenerationError:
                raise
            except Exception as error:
                raise FeatureGenerationError(
                    f"Feature generator {generator.name!r} failed."
                ) from error

            elapsed = perf_counter() - start

            new_columns = generator.generated_features

            feature_set.add_feature_group(
                group_name=generator.category,
                columns=new_columns,
            )

            if self.logger:

                self.logger.info(
                    ("%s finished (%d new features, %.3f s)"),
                    generator.name,
                    len(new_columns),
                    elapsed,
                )

        return feature_set

    # ------------------------------------------------

    @property
    def feature_generators(self):

        return self.registry.list_features()

    @property
    def total_feature_groups(self) -> int:

        return len(self.registry)
    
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

        missing = [
            c
            for c in required
            if c not in df.columns
        ]

        if missing:
            raise FeatureGenerationError(
                f"Missing required columns: {missing}"
            )
