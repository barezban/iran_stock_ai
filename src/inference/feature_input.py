"""Resolve one checksum-verified feature artifact and complete trading date."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.features.cross_sectional_artifact import (
    CROSS_SECTIONAL_ARTIFACT_NAME,
    CrossSectionalArtifactReader,
)

from .configuration import DailyInferenceConfig
from .contracts import (
    DailyInferenceRequest,
    FeatureSnapshotReference,
    ResolvedInferenceInput,
)
from .model_bundle import LoadedChampionModelBundle


class _FeatureReader(Protocol):
    def iter_partitions(
        self,
        reference: ArtifactReference,
        *,
        symbols: tuple[str, ...] | None = None,
        date_start: pd.Timestamp | None = None,
        date_end: pd.Timestamp | None = None,
        columns: tuple[str, ...] | None = None,
    ): ...


@dataclass(slots=True)
class LoadedInferenceInput:
    """Run-local feature frame paired with its lightweight immutable lineage."""

    resolved: ResolvedInferenceInput
    dataframe: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.resolved, ResolvedInferenceInput):
            raise TypeError("resolved must be ResolvedInferenceInput.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        snapshot = self.resolved.feature_snapshot
        expected_columns = ("Date", "Symbol", *snapshot.feature_columns)
        if tuple(self.dataframe.columns) != expected_columns:
            raise ArtifactContractError(
                "Loaded feature columns differ from the resolved snapshot."
            )
        if len(self.dataframe) != snapshot.row_count:
            raise ArtifactContractError(
                "Loaded feature rows differ from the resolved snapshot."
            )
        dates = pd.to_datetime(self.dataframe["Date"], errors="raise")
        if dates.dt.tz is not None or set(dates.dt.normalize()) != {
            snapshot.trading_date
        }:
            raise ArtifactContractError(
                "Loaded feature date differs from the resolved snapshot."
            )
        symbols = tuple(sorted(self.dataframe["Symbol"].tolist()))
        if symbols != snapshot.symbols:
            raise ArtifactContractError(
                "Loaded feature symbols differ from the resolved snapshot."
            )
        observed_dtypes = tuple(
            str(self.dataframe[name].dtype) for name in snapshot.feature_columns
        )
        if observed_dtypes != snapshot.feature_dtypes:
            raise ArtifactContractError(
                "Loaded feature dtypes differ from the resolved snapshot."
            )
        if fingerprint(self.dataframe) != snapshot.feature_data_fingerprint:
            raise ArtifactContractError(
                "Loaded feature data differs from the resolved snapshot."
            )

    @property
    def snapshot(self) -> FeatureSnapshotReference:
        return self.resolved.feature_snapshot


class DailyFeatureInputResolver:
    """Resolve the latest usable date from one explicit feature generation."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: DailyInferenceConfig | None = None,
        feature_reader: _FeatureReader | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.config = config or DailyInferenceConfig()
        if not isinstance(self.config, DailyInferenceConfig):
            raise TypeError("config must be DailyInferenceConfig.")
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)

    def resolve(
        self,
        request: DailyInferenceRequest,
        bundle: LoadedChampionModelBundle,
    ) -> LoadedInferenceInput:
        """Resolve the latest complete date from the requested artifact."""
        if not isinstance(request, DailyInferenceRequest):
            raise TypeError("request must be DailyInferenceRequest.")

        reference = request.feature_reference
        if (
            not isinstance(reference, ArtifactReference)
            or reference.name != CROSS_SECTIONAL_ARTIFACT_NAME
        ):
            raise ArtifactContractError(
                "Daily inference requires a cross-sectional feature artifact."
            )
        self._validate_feature_isolation(reference)
        required_features = tuple(bundle.required_features)
        if not required_features or len(required_features) != len(
            set(required_features)
        ):
            raise ArtifactContractError(
                "The champion does not define a valid feature union."
            )
        if {"Date", "Symbol"}.intersection(required_features):
            raise ArtifactContractError(
                "Frozen model features cannot include inference identity columns."
            )

        projected_columns = ("Date", "Symbol", *required_features)
        parts = tuple(
            self.feature_reader.iter_partitions(
                reference,
                symbols=request.symbols,
                date_end=request.as_of_date,
                columns=projected_columns,
            )
        )
        if not parts:
            raise ArtifactContractError(
                "The feature artifact has no observations within the request bound."
            )
        if any(getattr(value, "reference", reference) != reference for value in parts):
            raise ArtifactContractError(
                "Feature partitions differ from the resolved artifact reference."
            )
        frame = pd.concat(
            [value.dataframe for value in parts],
            ignore_index=True,
            copy=False,
        )
        frame = self._validate_and_project(
            frame,
            required_features=required_features,
            request=request,
        )
        selected = self._select_latest_complete_date(
            frame,
            request=request,
            required_features=required_features,
        )
        selected = selected.loc[:, list(projected_columns)].sort_values(
            "Symbol", kind="stable", ignore_index=True
        )
        feature_data_fingerprint = fingerprint(selected)
        snapshot = FeatureSnapshotReference(
            feature_reference=reference,
            trading_date=pd.Timestamp(selected["Date"].iloc[0]),
            symbols=tuple(selected["Symbol"].tolist()),
            feature_columns=required_features,
            feature_dtypes=tuple(
                str(selected[name].dtype) for name in required_features
            ),
            feature_data_fingerprint=feature_data_fingerprint,
        )
        resolved = ResolvedInferenceInput(
            request=request,
            bundle=bundle.pinned,
            feature_snapshot=snapshot,
        )
        return LoadedInferenceInput(resolved=resolved, dataframe=selected)

    def _validate_feature_isolation(self, reference: ArtifactReference) -> None:
        """Require the feature manifest to belong to this runtime profile."""
        if not self.config.strict_feature_isolation:
            return
        data_root = Path(self.paths.data_dir)
        feature_root = Path(self.paths.feature_data_dir).resolve()
        manifest_path = reference.resolve(data_root)
        if manifest_path != feature_root and feature_root not in manifest_path.parents:
            raise ArtifactContractError(
                "Strict feature isolation rejected an artifact outside the "
                f"configured feature directory: {reference.manifest_path!r}."
            )

    def _validate_and_project(
        self,
        frame: pd.DataFrame,
        *,
        required_features: tuple[str, ...],
        request: DailyInferenceRequest,
    ) -> pd.DataFrame:
        expected_columns = ("Date", "Symbol", *required_features)
        if frame.empty or not frame.columns.is_unique:
            raise ArtifactContractError(
                "Inference feature input is empty or malformed."
            )
        missing = set(expected_columns).difference(frame.columns)
        if missing:
            raise ArtifactContractError(
                f"Required inference feature columns are absent: {sorted(missing)}."
            )
        projected = frame.loc[:, list(expected_columns)].copy(deep=False)
        try:
            dates = pd.to_datetime(projected["Date"], errors="raise")
        except (TypeError, ValueError) as error:
            raise ArtifactContractError(
                "Inference feature dates are invalid."
            ) from error
        if (
            dates.isna().any()
            or dates.dt.tz is not None
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise ArtifactContractError(
                "Inference feature dates must be normalized and timezone-naive."
            )
        projected = projected.assign(Date=dates)
        symbols = projected["Symbol"]
        if symbols.isna().any() or any(
            not isinstance(value, str) or not value.strip() for value in symbols
        ):
            raise ArtifactContractError(
                "Inference feature symbols must be non-blank strings."
            )
        if projected.duplicated(["Date", "Symbol"]).any():
            raise ArtifactContractError(
                "Inference features contain duplicate Date/Symbol observations."
            )
        if request.as_of_date is not None:
            projected = projected.loc[projected["Date"] <= request.as_of_date]
        if request.symbols is not None:
            projected = projected.loc[projected["Symbol"].isin(request.symbols)]
        if projected.empty:
            raise ArtifactContractError(
                "The feature artifact has no observations within the request bound."
            )
        return projected

    def _select_latest_complete_date(
        self,
        frame: pd.DataFrame,
        *,
        request: DailyInferenceRequest,
        required_features: tuple[str, ...],
    ) -> pd.DataFrame:
        requested = set(request.symbols or ())
        for trading_date in sorted(frame["Date"].unique(), reverse=True):
            daily = frame.loc[frame["Date"] == trading_date]
            observed = set(daily["Symbol"])
            if (
                requested
                and self.config.symbol_completeness_policy == "requested_universe"
                and observed != requested
            ):
                continue
            if not observed:
                continue
            if (
                self.config.missing_value_policy == "reject"
                and daily.loc[:, list(required_features)].isna().any().any()
            ):
                continue
            if self._contains_infinity(daily, required_features):
                continue
            return daily
        universe = "requested symbol universe" if requested else "available universe"
        raise ArtifactContractError(
            "No complete valid trading date exists for the "
            f"{universe} within the request bound."
        )

    @staticmethod
    def _contains_infinity(
        frame: pd.DataFrame,
        required_features: tuple[str, ...],
    ) -> bool:
        for name in required_features:
            try:
                values = frame[name].to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError) as error:
                raise ArtifactContractError(
                    f"Feature {name!r} is not numeric."
                ) from error
            if np.isinf(values).any():
                return True
        return False


__all__ = ["DailyFeatureInputResolver", "LoadedInferenceInput"]
