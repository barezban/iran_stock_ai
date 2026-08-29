"""Load only persisted selected-feature values for dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Iterator, Mapping

import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.features.artifact_io import FeatureDataReader
from src.features.base import FeatureSet
from src.features.cross_sectional_artifact import CrossSectionalArtifactReader
from src.features.selection_artifact import (
    SelectedFeatureArtifactReader,
    SelectedFeatureSchema,
)
from src.features.selection.artifacts import (
    SupervisedSelectionArtifactReader,
    SupervisedSelectionSchema,
)


FinalSelectionSchema = SelectedFeatureSchema | SupervisedSelectionSchema


@dataclass(frozen=True, slots=True)
class SelectedFeatureInputResult:
    """Projected per-symbol features plus their selection lineage."""

    features: Mapping[str, FeatureSet]
    selection: FinalSelectionSchema

    def __post_init__(self) -> None:
        if not self.features:
            raise ValueError("features cannot be empty.")
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))


@dataclass(frozen=True, slots=True)
class SelectedFeatureReadFilter:
    """Symbol/date predicate applied before selected values are retained."""

    symbols: tuple[str, ...] | None = None
    date_start: pd.Timestamp | str | None = None
    date_end: pd.Timestamp | str | None = None

    def __post_init__(self) -> None:
        if self.symbols is not None:
            symbols = tuple(self.symbols)
            if not symbols or any(
                not isinstance(value, str) or not value.strip() for value in symbols
            ):
                raise ValueError("symbols must contain non-blank strings.")
            symbols = tuple(value.strip() for value in symbols)
            if len(set(symbols)) != len(symbols):
                raise ValueError("symbols cannot contain duplicates.")
            object.__setattr__(self, "symbols", symbols)
        for name in ("date_start", "date_end"):
            value = getattr(self, name)
            if value is not None:
                date = pd.Timestamp(value)
                if pd.isna(date) or date.tz is not None or date != date.normalize():
                    raise ValueError(f"{name} must be a normalized date.")
                object.__setattr__(self, name, date)
        if (
            self.date_start is not None
            and self.date_end is not None
            and self.date_start > self.date_end
        ):
            raise ValueError("date_start cannot follow date_end.")


@dataclass(frozen=True, slots=True)
class SelectedFeaturePartitionReadResult:
    """One projected source partition with selection and source lineage."""

    dataframe: pd.DataFrame
    selection: FinalSelectionSchema
    source_reference: ArtifactReference


class SelectedFeatureInputLoader:
    """Project persisted feature artifacts before handing data to the builder."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.selection_reader = SelectedFeatureArtifactReader(paths)
        self.supervised_selection_reader = SupervisedSelectionArtifactReader(paths)
        self.feature_reader = FeatureDataReader(paths)
        self.cross_sectional_reader = CrossSectionalArtifactReader(paths)

    def load(
        self,
        selection_reference: ArtifactReference | None = None,
        *,
        selection_name: str = "default",
        filter: SelectedFeatureReadFilter | None = None,
    ) -> SelectedFeatureInputResult:
        """Load Date, Symbol, and selected values from the recorded sources."""
        reference = selection_reference or self.selection_reader.latest(selection_name)
        selection = self._read_selection(reference)
        frames = [
            value.dataframe
            for value in self.iter_partitions(
                reference,
                selection_name=selection_name,
                filter=filter,
            )
        ]
        if not frames:
            raise DataValidationError("Selected-feature filters matched no observations.")
        panel = pd.concat(frames, ignore_index=True, copy=False)
        del frames
        if panel.duplicated([DATE_COLUMN, SYMBOL_COLUMN]).any():
            raise DataValidationError("Selected feature panel has duplicate observations.")
        result = {
            str(symbol): self._feature_set(group, str(symbol), selection)
            for symbol, group in panel.groupby(SYMBOL_COLUMN, sort=True, observed=True)
        }
        del panel
        return SelectedFeatureInputResult(result, selection)

    def iter_partitions(
        self,
        selection_reference: ArtifactReference | None = None,
        *,
        selection_name: str = "default",
        filter: SelectedFeatureReadFilter | None = None,
    ) -> Iterator[SelectedFeaturePartitionReadResult]:
        """Yield one complete selected-feature input per persisted source."""
        query = filter or SelectedFeatureReadFilter()
        if not isinstance(query, SelectedFeatureReadFilter):
            raise TypeError("filter must be SelectedFeatureReadFilter.")
        reference = selection_reference or self.selection_reader.latest(selection_name)
        selection = self._read_selection(reference)
        selected = selection.selected_features
        source_references = self._source_references(selection)
        if len(source_references) == 1:
            source = source_references[0]
            source_manifest = source.load(Path(self.paths.data_dir))
            self._validate_selected_columns(selection, source_manifest)
            if source_manifest.attributes.get("artifact_kind") == "cross_sectional":
                full_panel = self.cross_sectional_reader.read(source).dataframe
                projected = self._project(full_panel, selected, query)
                if not projected.empty:
                    yield SelectedFeaturePartitionReadResult(
                        projected, selection, source
                    )
                del full_panel, projected
                return

        for source in source_references:
            if query.symbols is not None and source.name not in query.symbols:
                continue
            loaded = self.feature_reader.read(source)
            self._validate_selected_columns(selection, loaded.manifest)
            frame = loaded.feature_set.dataframe
            identified = frame.loc[:, [DATE_COLUMN, *selected]].copy(deep=True)
            identified[SYMBOL_COLUMN] = source.name
            projected = self._project(identified, selected, query)
            if not projected.empty:
                yield SelectedFeaturePartitionReadResult(
                    projected, selection, source
                )
            del loaded, frame, identified, projected

    @staticmethod
    def _project(
        frame: pd.DataFrame,
        selected: tuple[str, ...],
        query: SelectedFeatureReadFilter,
    ) -> pd.DataFrame:
        missing = [
            name
            for name in (DATE_COLUMN, SYMBOL_COLUMN, *selected)
            if name not in frame
        ]
        if missing:
            raise ArtifactContractError(
                f"Selected-feature source columns are absent: {missing}."
            )
        mask = pd.Series(True, index=frame.index)
        if query.symbols is not None:
            mask &= frame[SYMBOL_COLUMN].isin(query.symbols)
        if query.date_start is not None:
            mask &= frame[DATE_COLUMN] >= query.date_start
        if query.date_end is not None:
            mask &= frame[DATE_COLUMN] <= query.date_end
        return frame.loc[
            mask, [DATE_COLUMN, SYMBOL_COLUMN, *selected]
        ].copy(deep=True).reset_index(drop=True)

    @staticmethod
    def _feature_set(
        frame: pd.DataFrame,
        symbol: str,
        selection: FinalSelectionSchema,
    ) -> FeatureSet:
        normalized = frame.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
        feature_set = FeatureSet(
            normalized,
            metadata={
                "symbol": symbol,
                "selection_reference": selection.reference,
                "feature_source_artifacts": SelectedFeatureInputLoader._source_references(
                    selection
                ),
                "source_columns": (DATE_COLUMN, SYMBOL_COLUMN),
                "generator_order": (type(selection).__name__,),
            },
        )
        feature_set.add_feature_group(
            "selected_features",
            selection.selected_features,
            owner_name="FeatureSelectionPipeline",
        )
        return feature_set

    @staticmethod
    def _validate_selected_columns(
        selection: FinalSelectionSchema,
        manifest: object,
    ) -> None:
        from src.core.artifacts import ArtifactManifest

        if not isinstance(manifest, ArtifactManifest):
            raise TypeError("manifest must be ArtifactManifest.")
        registered = {
            column.name for column in manifest.columns if column.role == "feature"
        }
        missing = set(selection.selected_features).difference(registered)
        if missing:
            raise ArtifactContractError(
                "Selected names are not registered source features: "
                f"{sorted(missing)}."
            )

    def _read_selection(
        self, reference: ArtifactReference
    ) -> FinalSelectionSchema:
        manifest = reference.load(Path(self.paths.data_dir))
        if manifest.attributes.get("artifact_kind") == "supervised_feature_selection":
            return self.supervised_selection_reader.read(reference)
        return self.selection_reader.read(reference)

    @staticmethod
    def _source_references(
        selection: FinalSelectionSchema,
    ) -> tuple[ArtifactReference, ...]:
        if isinstance(selection, SupervisedSelectionSchema):
            return (selection.source_feature_reference,)
        return selection.source_references


class SelectedFeatureValueReader(SelectedFeatureInputLoader):
    """Explicit reader façade for iterative selected-feature values."""
