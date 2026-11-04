"""Disk-backed coordinator for target-independent feature filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path

import pandas as pd

from config.constants import DATE_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError

from src.features.cross_sectional_artifact import CrossSectionalArtifactReader, VerifiedFeaturePanel

from .feature_selector import SelectionFitContext, SelectionResult
from .artifacts import (
    UnsupervisedSelectionArtifactWriter,
    UnsupervisedSelectionWriteResult,
)
from .unsupervised import (
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionPipeline,
)


@dataclass(frozen=True, slots=True)
class UnsupervisedSelectionCoordinatorConfig:
    """Input artifact and target-independent filtering policy."""

    selector: UnsupervisedFeatureSelectionConfig = field(
        default_factory=UnsupervisedFeatureSelectionConfig
    )
    code_version: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.selector, UnsupervisedFeatureSelectionConfig):
            raise TypeError("selector must be UnsupervisedFeatureSelectionConfig.")
        if self.code_version is not None and (
            not isinstance(self.code_version, str) or not self.code_version.strip()
        ):
            raise ValueError("code_version must be a non-blank string or None.")


@dataclass(frozen=True, slots=True)
class UnsupervisedSelectionReport:
    training_id: str
    training_rows: int
    training_start: pd.Timestamp
    training_end: pd.Timestamp
    input_features: int
    selected_features: int
    feature_reference: ArtifactReference
    selection_reference: ArtifactReference


@dataclass(frozen=True, slots=True)
class UnsupervisedSelectionResult:
    write_result: UnsupervisedSelectionWriteResult
    selection: SelectionResult
    report: UnsupervisedSelectionReport


from .progress import operation, reported_schema


class UnsupervisedFeatureSelectionCoordinator:
    """Read canonical market features and persist one candidate schema."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: UnsupervisedSelectionCoordinatorConfig | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        selection_writer: UnsupervisedSelectionArtifactWriter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.config = config or UnsupervisedSelectionCoordinatorConfig()
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.selection_writer = selection_writer or UnsupervisedSelectionArtifactWriter(paths)
        if self.feature_reader.paths.data_dir != paths.data_dir:
            raise ValueError("feature_reader must share the configured data root.")
        if self.selection_writer.paths.data_dir != paths.data_dir:
            raise ValueError("selection_writer must share the configured data root.")
        self.last_report: UnsupervisedSelectionReport | None = None

    @reported_schema("unsupervised")
    def run(
        self,
        *,
        training_dates: pd.DatetimeIndex,
        feature_reference: ArtifactReference | None = None,
        training_id: str | None = None,
        selection_name: str | None = None,
        panel: VerifiedFeaturePanel | None = None,
    ) -> UnsupervisedSelectionResult:
        dates = self._validate_training_dates(training_dates)
        resolved = feature_reference or self.feature_reader.latest()
        panel = panel or self.feature_reader.open_verified(resolved)
        if panel.reference != resolved:
            raise DataValidationError("Pinned panel differs from selection input.")
        feature_columns = panel.feature_columns
        if not feature_columns:
            raise DataValidationError("Cross-sectional artifact registers no features.")
        fit_id = training_id or f"train-{fingerprint(dates.astype('int64').to_numpy())[:16]}"
        if not isinstance(fit_id, str) or not fit_id.strip():
            raise ValueError("training_id must be a non-blank string.")
        context = SelectionFitContext(
            fold_id=fit_id.strip(),
            partition="train",
            split_strategy="expanding_walk_forward",
            metadata={
                "training_dates_fingerprint": fingerprint(
                    dates.astype("int64").to_numpy()
                ),
                "feature_artifact_id": resolved.artifact_id,
                "training_start": dates[0].isoformat(),
                "training_end": dates[-1].isoformat(),
                "target_independent": True,
            },
        )
        pipeline = UnsupervisedFeatureSelectionPipeline(self.config.selector)
        if panel.storage_format == "parquet":
            keys = panel.read_feature_set(dates, ()).dataframe
            observed_dates = keys[DATE_COLUMN]
            if keys.empty:
                raise DataValidationError("Training dates matched no feature observations.")

            def read_block(names: tuple[str, ...]) -> pd.DataFrame:
                projected = panel.read_feature_set(dates, names).dataframe
                if not projected.loc[:, keys.columns].equals(keys):
                    raise DataValidationError("Feature projection changed training row identities.")
                return projected.loc[:, names]

            pipeline.fit_blocks(feature_columns, read_block, fit_context=context)
        else:
            # Repeated column requests would deserialize the entire legacy payload.
            frame = panel.read_feature_set(dates).dataframe
            observed_dates = frame[DATE_COLUMN]
            pipeline.fit(frame.loc[:, feature_columns], fit_context=context)
        decision = pipeline.get_result()
        name = selection_name or fit_id.strip()
        operation("persisting unsupervised schema")
        written = self.selection_writer.write_pipeline(
            pipeline,
            source_feature_reference=resolved,
            selection_name=name,
            code_version=self.config.code_version or self._implementation_fingerprint(),
        )
        report = UnsupervisedSelectionReport(
            training_id=fit_id.strip(),
            training_rows=len(observed_dates),
            training_start=pd.Timestamp(observed_dates.min()),
            training_end=pd.Timestamp(observed_dates.max()),
            input_features=len(feature_columns),
            selected_features=len(decision.selected_features),
            feature_reference=resolved,
            selection_reference=written.schema.reference,
        )
        self.last_report = report
        return UnsupervisedSelectionResult(written, decision, report)

    @staticmethod
    def _validate_training_dates(value: pd.DatetimeIndex) -> pd.DatetimeIndex:
        if not isinstance(value, pd.DatetimeIndex):
            raise TypeError("training_dates must be a DatetimeIndex.")
        dates = value.copy()
        if (
            dates.empty
            or dates.hasnans
            or not dates.is_unique
            or dates.tz is not None
            or not dates.equals(dates.normalize())
            or not dates.is_monotonic_increasing
        ):
            raise ValueError(
                "training_dates must be unique, normalized, timezone-naive, and increasing."
            )
        return dates

    @staticmethod
    def _implementation_fingerprint() -> str:
        digest = sha256()
        root = Path(__file__).resolve().parent
        for name in ("unsupervised.py", "unsupervised_coordinator.py", "artifacts.py"):
            digest.update(name.encode("utf-8"))
            digest.update((root / name).read_bytes())
        return digest.hexdigest()
