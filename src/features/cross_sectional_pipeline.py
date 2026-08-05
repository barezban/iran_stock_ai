"""Panel-level orchestration for cross-sectional feature generation."""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Mapping
from typing import TypeAlias

import pandas as pd

from config.paths import Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.pipeline import Pipeline

from .base import BaseFeatureGenerator, FeatureContext, FeatureSet
from .cross_sectional import CrossSectionalFeatures
from .pipeline import FeaturePipeline, FeaturePipelineConfig
from .universe_pipeline import UniverseFeatureResult


PanelSymbolInput: TypeAlias = pd.DataFrame | FeatureSet
PanelUniverseInput: TypeAlias = (
    Mapping[str, PanelSymbolInput] | UniverseFeatureResult
)


class CrossSectionalFeaturePipeline(FeaturePipeline):
    """Assemble per-symbol features and run one universe-level generator.

    ``UniverseFeaturePipeline`` deliberately isolates symbols while generating
    time-series features. This pipeline owns the following boundary: it combines
    those outputs into a unique-index long panel, adds or validates the symbol
    identity, and only then runs :class:`CrossSectionalFeatures`.
    """

    def __init__(
        self,
        generator: CrossSectionalFeatures | None = None,
        *,
        context: FeatureContext | None = None,
        settings: Settings = DEFAULT_SETTINGS,
        paths: Paths | None = None,
        pipeline_config: FeaturePipelineConfig | None = None,
        logger: logging.Logger | None = None,
        max_run_history: int = 100,
    ) -> None:
        super().__init__(
            context=context,
            logger=logger,
            settings=settings,
            paths=paths,
            config=pipeline_config,
            max_run_history=max_run_history,
        )
        self.generator = generator or CrossSectionalFeatures()
        if not isinstance(self.generator, CrossSectionalFeatures):
            raise TypeError("generator must be CrossSectionalFeatures.")
        if not self.add(self.generator):
            raise ValueError(
                "The cross-sectional feature group is disabled by configuration."
            )
        self._source_feature_groups: dict[str, list[str]] = {}
        self._source_feature_owners: dict[str, str] = {}
        self._universe_symbols: tuple[str, ...] = ()
        self._universe_report: object | None = None

    def add(self, feature: BaseFeatureGenerator) -> bool:
        """Register the one permitted universe-level generator."""

        if not isinstance(feature, CrossSectionalFeatures):
            raise TypeError(
                "CrossSectionalFeaturePipeline only accepts CrossSectionalFeatures."
            )
        accepted = self.registry.register(feature)
        if accepted:
            if feature.name in self.config.cached_generators:
                feature.cache_enabled = True
            Pipeline.add_stage(self, feature)
        return accepted

    def fit(self, universe: PanelUniverseInput) -> "CrossSectionalFeaturePipeline":
        """Fit the panel generator using assembled per-symbol feature output."""

        panel = self._prepare_panel(universe)
        FeaturePipeline.fit(self, panel)
        return self

    def transform(self, universe: PanelUniverseInput) -> FeatureSet:
        """Return source and cross-sectional features in one long panel."""

        panel = self._prepare_panel(universe)
        generated = FeaturePipeline.transform(self, panel)
        return self._merge_feature_identity(generated)

    def fit_transform(self, universe: PanelUniverseInput) -> FeatureSet:
        """Fit and transform the assembled universe panel."""

        panel = self._prepare_panel(universe)
        generated = FeaturePipeline.fit_transform(self, panel)
        return self._merge_feature_identity(generated)

    def run(self, universe: PanelUniverseInput) -> FeatureSet:
        """Use the compatibility lifecycle for the assembled universe panel."""

        return self.transform(universe)

    def _prepare_panel(self, universe: PanelUniverseInput) -> pd.DataFrame:
        if isinstance(universe, UniverseFeatureResult):
            mapping: Mapping[str, PanelSymbolInput] = universe.feature_sets
            self._universe_report = universe.report
        elif isinstance(universe, Mapping):
            mapping = universe
            self._universe_report = None
        else:
            raise TypeError(
                "universe must be a symbol mapping or UniverseFeatureResult."
            )

        if not mapping:
            raise ValueError("Cross-sectional universe cannot be empty.")

        items: list[tuple[str, PanelSymbolInput]] = []
        normalized_symbols: set[str] = set()
        for raw_symbol, value in mapping.items():
            if not isinstance(raw_symbol, str) or not raw_symbol.strip():
                raise ValueError("Universe symbols must be non-blank strings.")
            symbol = unicodedata.normalize("NFC", raw_symbol).strip()
            normalized = symbol.casefold()
            if normalized in normalized_symbols:
                raise ValueError(f"Duplicate normalized universe symbol: {symbol!r}.")
            normalized_symbols.add(normalized)
            if not isinstance(value, (pd.DataFrame, FeatureSet)):
                raise TypeError(
                    f"Universe value for {symbol!r} must be DataFrame or FeatureSet."
                )
            items.append((symbol, value))

        uses_feature_sets = tuple(isinstance(value, FeatureSet) for _, value in items)
        if any(uses_feature_sets) and not all(uses_feature_sets):
            raise TypeError(
                "Universe values must be uniformly DataFrame or uniformly FeatureSet."
            )

        self._source_feature_groups = {}
        self._source_feature_owners = {}
        if all(uses_feature_sets):
            first = items[0][1]
            assert isinstance(first, FeatureSet)
            self._source_feature_groups = {
                group: list(columns)
                for group, columns in first.feature_groups.items()
            }
            self._source_feature_owners = dict(first.feature_owners)
            for symbol, value in items[1:]:
                assert isinstance(value, FeatureSet)
                if value.feature_groups != self._source_feature_groups:
                    raise ValueError(
                        f"Feature-group schema for {symbol!r} differs from the universe."
                    )
                if value.feature_owners != self._source_feature_owners:
                    raise ValueError(
                        f"Feature ownership for {symbol!r} differs from the universe."
                    )

        frames: list[pd.DataFrame] = []
        expected_columns: tuple[object, ...] | None = None
        symbol_column = self.generator.config.symbol_column
        for symbol, value in items:
            source = value.dataframe if isinstance(value, FeatureSet) else value
            self.generator._validate_frame_contract(source)
            if source.empty:
                raise ValueError(f"Universe frame for {symbol!r} cannot be empty.")
            columns = tuple(source.columns)
            if expected_columns is None:
                expected_columns = columns
            elif columns != expected_columns:
                raise ValueError(
                    f"Column schema for {symbol!r} differs from the universe."
                )

            frame = source.copy(deep=True)
            if symbol_column in frame.columns:
                observed = frame[symbol_column].astype("string").str.strip()
                if observed.isna().any() or not observed.eq(symbol).all():
                    raise ValueError(
                        f"Column {symbol_column!r} does not match universe key "
                        f"{symbol!r}."
                    )
            else:
                frame[symbol_column] = symbol
            frames.append(frame)

        self._universe_symbols = tuple(symbol for symbol, _ in items)
        return pd.concat(frames, axis=0, ignore_index=True, sort=False)

    def _merge_feature_identity(self, generated: FeatureSet) -> FeatureSet:
        result = FeatureSet(
            dataframe=generated.dataframe,
            metadata=dict(generated.metadata),
        )
        result.metadata["universe_symbols"] = self._universe_symbols
        if self._universe_report is not None:
            result.metadata["universe_report"] = self._universe_report

        for group, columns in self._source_feature_groups.items():
            owners = tuple(
                dict.fromkeys(
                    self._source_feature_owners.get(column, group)
                    for column in columns
                )
            )
            for owner in owners:
                owned_columns = [
                    column
                    for column in columns
                    if self._source_feature_owners.get(column, group) == owner
                ]
                result.add_feature_group(
                    group,
                    owned_columns,
                    owner_name=owner,
                )

        for group, columns in generated.feature_groups.items():
            owners = tuple(
                dict.fromkeys(generated.feature_owners[column] for column in columns)
            )
            for owner in owners:
                result.add_feature_group(
                    group,
                    [
                        column
                        for column in columns
                        if generated.feature_owners[column] == owner
                    ],
                    owner_name=owner,
                )
        return result

    @staticmethod
    def _validate(df: pd.DataFrame) -> None:
        """Validate the generic long-panel contract without requiring OHLC."""

        CrossSectionalFeatures._validate_frame_contract(df)
