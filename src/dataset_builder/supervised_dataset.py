"""Build every model dataset from complete supervised-selection schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

import pandas as pd

from config.constants import TARGET_RELEVANCE
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.run_manifest import RunManifestStore, RunManifest, RunStage, RunOutput, RunReference
from src.core.provenance import configuration_fingerprint
from src.core.exceptions import DatasetBuildError
from src.utils.progress import NullProgressReporter, ProgressReporter, ProgressStatus
from src.features.cross_sectional_artifact import CrossSectionalArtifactReader, VerifiedFeaturePanel
from src.feature_selection.sampling import DeterministicTrainingSampler, SelectionSamplingConfig
from src.feature_selection import (
    SupervisedSelectionArtifactReader,
    SupervisedSelectionSchema,
    UnsupervisedSelectionArtifactReader,
)
from src.targets import (
    PartitionedTargetDatasetReader,
    TARGET_RELEVANCE_GRADE,
    TargetDatasetReference,
    TargetNameSchema,
    UniverseTargetSet,
)
from src.validation import (
    DatasetBuilderConfig,
    FeatureTargetJoinReport,
    FeatureTargetJoiner,
    WalkForwardPlan,
)

from .leakage import LeakageAuditReport, LeakageGuard
from .model_artifact import ModelDatasetArtifactWriter, ModelDatasetArtifactReader
from .reuse_reports import restore_build_reports
from .model_contracts import ModelDatasetKey
from .feature_provenance import fingerprint_feature_blocks
from .observation_plans import NarrowObservationPlans
from .progress import DatasetBuildProgress
from .model_materializer import (
    TargetFoldDatasetMaterializer,
    TargetFoldMaterializationReport,
)


@dataclass(frozen=True, slots=True)
class ModelDatasetBuildReport:
    """Linked audit trail for one target/horizon/fold build."""

    key: ModelDatasetKey
    selection_reference: ArtifactReference
    dataset_reference: ArtifactReference
    join: FeatureTargetJoinReport
    leakage: LeakageAuditReport
    materialization: TargetFoldMaterializationReport

    def __post_init__(self) -> None:
        if not isinstance(self.key, ModelDatasetKey):
            raise TypeError("key must be ModelDatasetKey.")
        if self.materialization.key != self.key:
            raise ValueError("Materialization report key differs from build key.")
        if (
            self.leakage.horizon != self.key.horizon
            or self.leakage.fold_id != self.key.fold_id
        ):
            raise ValueError("Leakage report differs from build key.")


@dataclass(frozen=True, slots=True)
class SupervisedDatasetBuildResult:
    """All persisted datasets for every required model key."""

    artifacts: Mapping[ModelDatasetKey, ArtifactReference]
    reports: tuple[ModelDatasetBuildReport, ...]
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    result_fingerprint: str
    run_reference: RunReference | None = None

    def __post_init__(self) -> None:
        artifacts = dict(self.artifacts)
        reports = tuple(self.reports)
        if not artifacts or len(artifacts) != len(reports):
            raise ValueError("Artifacts and reports must be non-empty and aligned.")
        if tuple(sorted(artifacts)) != tuple(report.key for report in reports):
            raise ValueError("Artifact keys and ordered reports differ.")
        if any(artifacts[report.key] != report.dataset_reference for report in reports):
            raise ValueError("Report dataset references differ from artifacts.")
        if not isinstance(self.result_fingerprint, str) or len(self.result_fingerprint) != 64:
            raise ValueError("result_fingerprint must be a SHA-256 fingerprint.")
        if self.run_reference is not None and (
            not isinstance(self.run_reference, RunReference)
            or self.run_reference.workflow != "dataset_building"
        ):
            raise ValueError("run_reference must identify a dataset_building run.")
        object.__setattr__(self, "artifacts", MappingProxyType(artifacts))
        object.__setattr__(self, "reports", reports)


class SupervisedWalkForwardDatasetBuilder:
    """Canonical builder for all target/horizon/fold-specific datasets."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        config: DatasetBuilderConfig | None = None,
        selection_reader: SupervisedSelectionArtifactReader | None = None,
        candidate_reader: UnsupervisedSelectionArtifactReader | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        target_reader: PartitionedTargetDatasetReader | None = None,
        writer: ModelDatasetArtifactWriter | None = None,
        progress: ProgressReporter | None = None,
        provenance_block_size: int = 32,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.run_store = RunManifestStore(paths.data_dir, Path(paths.dataset_data_dir) / "runs")
        if type(provenance_block_size) is not int or provenance_block_size < 1:
            raise ValueError("provenance_block_size must be a positive integer")
        self.provenance_block_size = provenance_block_size
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.config = config or DatasetBuilderConfig()
        self.selection_reader = selection_reader or SupervisedSelectionArtifactReader(paths)
        self.candidate_reader = candidate_reader or UnsupervisedSelectionArtifactReader(paths)
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.target_reader = target_reader or PartitionedTargetDatasetReader(paths)
        self.writer = writer or ModelDatasetArtifactWriter(paths)
        roots = (
            self.selection_reader.paths.data_dir,
            self.candidate_reader.paths.data_dir,
            self.feature_reader.paths.data_dir,
            self.target_reader.paths.data_dir,
            self.writer.paths.data_dir,
        )
        if any(value != paths.data_dir for value in roots):
            raise ValueError("Builder dependencies must share the configured data root.")

    def build_all(
        self,
        selection_references: Sequence[ArtifactReference] | None = None,
    ) -> SupervisedDatasetBuildResult:
        """Build and persist every target, horizon, and fold represented by schemas."""
        progress = DatasetBuildProgress(self.progress)
        progress.overall(ProgressStatus.STARTED)
        try:
            result = self._build_all(selection_references, progress=progress)
            progress.finish()
            return result
        except BaseException as error:
            progress.fail(error)
            raise

    def _build_all(
        self,
        selection_references: Sequence[ArtifactReference] | None,
        *,
        progress: DatasetBuildProgress,
    ) -> SupervisedDatasetBuildResult:
        """Execute a build with isolated, non-persisted progress state."""
        progress.phase("reading supervised selection schemas")
        references = (
            self.selection_reader.completed_references()
            if selection_references is None
            else tuple(selection_references)
        )
        schemas = self._read_schemas(references)
        progress.plan(len(schemas))
        progress.phase("validating input lineage")
        feature_reference, target_reference = self._validate_lineage(schemas)
        progress.phase("reading target artifact")
        targets = self.target_reader.read_reference(target_reference)
        progress.phase("validating target/horizon/fold coverage")
        self._validate_coverage(schemas, TargetNameSchema(targets.config))
        progress.phase("verifying feature artifact")
        panel = self.feature_reader.open_verified(feature_reference)
        artifacts: dict[ModelDatasetKey, ArtifactReference] = {}
        reports: list[ModelDatasetBuildReport] = []
        configuration_identity = fingerprint(asdict(self.config))
        code_version = self._implementation_fingerprint()

        plans = NarrowObservationPlans(panel, targets)
        try:
            for schema in sorted(
                schemas,
                key=lambda value: (value.horizon, value.fold_id, value.target_name),
            ):
                key = ModelDatasetKey(schema.target_name, schema.horizon, schema.fold_id)
                progress.start_dataset(key)
                fold = schema.fold
                dates = fold.train_dates.union(fold.validation_dates).union(fold.test_dates)
                local_config = replace(
                    self.config,
                    horizons=(schema.horizon,),
                    feature_columns=schema.selected_features,
                )
                reusable = ModelDatasetArtifactReader(self.paths).reusable(
                    schema, configuration_fingerprint=fingerprint(asdict(local_config)),
                    code_version=code_version,
                )
                if reusable is not None:
                    reference, manifest = reusable
                    join_report, leakage_report, materialization_report = restore_build_reports(manifest)
                    artifacts[key] = reference
                    reports.append(ModelDatasetBuildReport(
                        key, schema.reference, reference, join_report,
                        leakage_report, materialization_report,
                    ))
                    progress.published(reused=True)
                    continue
                progress.phase("validating selection training provenance")
                self._validate_training_fit(schema, panel, targets, plans=plans)
                progress.phase("reading selected features for train/validation/test")
                features = panel.read_feature_set(dates, schema.selected_features)
                progress.phase("joining selected features and targets")
                joined = FeatureTargetJoiner(local_config).join_with_report(features, targets, dates=dates)
                del features
                if schema.fold.data_fingerprint != schema.training_provenance.metadata.get(
                    "fold_fingerprint"
                ):
                    raise DatasetBuildError("Selection fold fingerprint is disconnected.")
                progress.phase("checking leakage and purging overlapping labels")
                leakage = LeakageGuard(local_config).apply_with_report(
                    joined.observations, schema.fold
                )
                progress.phase("materializing train/validation/test matrices and ranking groups")
                materialized = TargetFoldDatasetMaterializer(
                    local_config
                ).materialize_with_report(
                    leakage.safe_fold,
                    target_name=schema.target_name,
                    selected_features=schema.selected_features,
                    selection_reference=schema.reference,
                )
                progress.phase("publishing dataset artifact")
                written = self.writer.write(
                    materialized.dataset,
                    selection_schema=schema,
                    configuration_fingerprint=fingerprint(asdict(local_config)),
                    code_version=code_version,
                    observation_fingerprint=joined.observations.data_fingerprint,
                    build_reports=(joined.report, leakage.report, materialized.report),
                )
                artifacts[key] = written.reference
                reports.append(
                    ModelDatasetBuildReport(
                        key=key,
                        selection_reference=schema.reference,
                        dataset_reference=written.reference,
                        join=joined.report,
                        leakage=leakage.report,
                        materialization=materialized.report,
                    )
                )
                del joined, leakage, materialized
                progress.published(reused=written.reused)
        finally:
            plans.clear()
        progress.finalizing()
        ordered_reports = tuple(sorted(reports, key=lambda value: value.key))
        identity = fingerprint(
            {
                "configuration": configuration_identity,
                "feature_artifact_id": feature_reference.artifact_id,
                "target_dataset_id": target_reference.dataset_id,
                "datasets": [
                    {
                        "key": asdict(report.key),
                        "artifact_id": report.dataset_reference.artifact_id,
                    }
                    for report in ordered_reports
                ],
            }
        )
        result = SupervisedDatasetBuildResult(
            artifacts=artifacts,
            reports=ordered_reports,
            feature_reference=feature_reference,
            target_reference=target_reference,
            result_fingerprint=identity,
        )
        progress.phase("verifying and publishing completed dataset collection")
        schema_by_key = {
            ModelDatasetKey(s.target_name, s.horizon, s.fold_id): s for s in schemas
        }
        if set(artifacts) != set(schema_by_key):
            raise DatasetBuildError("Dataset collection does not cover requested selection keys.")
        dataset_outputs = {}
        selection_outputs = {}
        for key, ref in sorted(artifacts.items()):
            schema = schema_by_key[key]
            manifest = ref.load(self.paths.data_dir)
            attrs = manifest.attributes
            if (manifest.source_artifacts != (schema.reference,)
                    or attrs.get("target_name") != key.target_name
                    or attrs.get("horizon") != key.horizon
                    or attrs.get("fold_id") != key.fold_id
                    or attrs.get("fold_fingerprint") != schema.fold.data_fingerprint
                    or attrs.get("feature_columns_json") != json.dumps(schema.selected_features)
                    or attrs.get("target_dataset_id") != target_reference.dataset_id
                    or attrs.get("candidate_artifact_id") != schema.candidate_reference.artifact_id):
                raise DatasetBuildError("Published dataset collection lineage is inconsistent.")
            label = json.dumps([key.target_name, key.horizon, key.fold_id], separators=(",", ":"))
            dataset_outputs[label] = RunOutput.artifact(ref)
            selection_outputs[label] = RunOutput.artifact(schema.reference)
        feature_manifest = feature_reference.load(self.paths.data_dir)
        run = RunManifest(
            workflow="dataset_building",
            expected_stages=("inputs", "selections", "datasets"),
            stages=(
                RunStage("inputs", {"features": RunOutput.artifact(feature_reference),
                                    "targets": RunOutput(asdict(target_reference))}),
                RunStage("selections", selection_outputs),
                RunStage("datasets", dataset_outputs),
            ),
            symbols=tuple(ref.name for ref in feature_manifest.source_artifacts),
            configuration_fingerprint=configuration_identity,
            code_version=code_version,
            details={"dataset_keys_json": json.dumps([
                [key.target_name, key.horizon, key.fold_id] for key in sorted(artifacts)]),
                     "dataset_count": str(len(artifacts)),
                     "result_fingerprint": identity},
        )
        return replace(result, run_reference=self.run_store.publish(run))

    def build(
        self,
        selection_references: Sequence[ArtifactReference] | None = None,
    ) -> Mapping[ModelDatasetKey, ArtifactReference]:
        """General API returning all persisted model-dataset references."""
        return self.build_all(selection_references).artifacts

    def _read_schemas(
        self, references: Sequence[ArtifactReference]
    ) -> tuple[SupervisedSelectionSchema, ...]:
        values = tuple(references)
        if not values or any(not isinstance(value, ArtifactReference) for value in values):
            raise ValueError("selection_references must contain artifacts.")
        schemas = tuple(self.selection_reader.read(value) for value in values)
        keys = [ModelDatasetKey(value.target_name, value.horizon, value.fold_id) for value in schemas]
        if len(keys) != len(set(keys)):
            raise DatasetBuildError("Supervised schemas contain duplicate model keys.")
        return schemas

    def _validate_training_fit(
        self,
        schema: SupervisedSelectionSchema,
        panel: VerifiedFeaturePanel,
        targets: UniverseTargetSet,
        *,
        plans: NarrowObservationPlans | None = None,
    ) -> None:
        """Reconstruct and verify the exact X/y used by supervised selection."""
        candidate = self.candidate_reader.read(schema.candidate_reference)
        candidate_config = replace(
            self.config,
            horizons=(schema.horizon,),
            feature_columns=candidate.selected_features,
        )
        dates = schema.fold.train_dates
        joiner = FeatureTargetJoiner(candidate_config)
        narrow_plan = not candidate_config.drop_rows_with_missing_features
        if narrow_plan:
            # Decide maturity, purging, ranking eligibility and sampling without
            # carrying candidate values through joins and filtering copies.
            if plans is not None and (plans.panel is not panel or plans.targets is not targets):
                raise DatasetBuildError("Observation plans belong to different input generations.")
            training = (plans or NarrowObservationPlans(panel, targets)).training(
                candidate_config, schema.fold,
            )
        else:
            # This nondefault policy is value-dependent; preserve its exact
            # semantics until blockwise missingness planning is implemented.
            obs = joiner.join_with_report(
                panel.read_feature_set(dates, candidate.selected_features), targets, dates=dates,
            ).observations.dataframe
            training = obs.loc[obs["LabelAvailable"] & (obs["LabelEndDate"] < schema.fold.validation_dates[0])].reset_index(drop=True)
            del obs
        if schema.prediction_task == "ranking":
            minimum_size = schema.training_provenance.metadata.get(
                "minimum_ranking_group_size"
            )
            if minimum_size != self.config.minimum_ranking_group_size:
                raise DatasetBuildError(
                    "Ranking selection and dataset builder use different minimum "
                    "group sizes."
                )
            group_sizes = training.groupby("Date", sort=False)["Symbol"].transform(
                "size"
            )
            training = training.loc[group_sizes >= minimum_size].reset_index(drop=True)
            if training.empty:
                raise DatasetBuildError(
                    "Ranking-group filtering removed every reconstructed training row."
                )
        metadata = schema.training_provenance.metadata
        if metadata.get("selection_sampling_applied"):
            policy = SelectionSamplingConfig(
                maximum_rows=metadata.get("sampling_maximum_rows", 25_000),
                random_state=metadata.get("sampling_random_state", 42),
                time_bins=metadata.get("sampling_time_bins", 20),
            )
            if configuration_fingerprint(policy) != metadata["selection_sampling_configuration_fingerprint"]:
                raise DatasetBuildError("Sampling policy is not reconstructable; rerun supervised selection.")
            sample = DeterministicTrainingSampler(policy).sample(
                training, task=schema.prediction_task, date_column="Date",
                symbol_column="Symbol", target_column=schema.target_name,
            )
            if sample.sample_fingerprint != metadata["selection_sampling_fingerprint"]:
                raise DatasetBuildError("Selection sampling provenance cannot be reproduced.")
            training = sample.frame
        if schema.prediction_task == "ranking":
            grade = training[TARGET_RELEVANCE_GRADE]
            qid = pd.Series(
                pd.factorize(training["Date"], sort=False)[0],
                index=training.index,
                dtype="int64",
                name="qid",
            )
            metadata = schema.training_provenance.metadata
            if (
                metadata.get("ranking_target_fingerprint") != fingerprint(grade)
                or metadata.get("ranking_group_fingerprint") != fingerprint(qid)
            ):
                raise DatasetBuildError(
                    "Ranking grade or daily query provenance cannot be reproduced."
                )
        if narrow_plan:
            selected_keys = pd.MultiIndex.from_frame(training.loc[:, ["Date", "Symbol"]])
            def read_block(names: tuple[str, ...]) -> pd.DataFrame:
                features = panel.read_feature_set(dates, names).dataframe
                for symbol, group in features.groupby("Symbol", sort=False, observed=True):
                    joiner._validate_feature_frame(group, str(symbol), names)
                keys = pd.MultiIndex.from_frame(features.loc[:, ["Date", "Symbol"]])
                if not keys.is_unique:
                    raise DatasetBuildError("Candidate feature keys are not unique.")
                positions = keys.get_indexer(selected_keys)
                if (positions < 0).any():
                    raise DatasetBuildError("Sampled observations are missing from candidate features.")
                return features.iloc[positions].loc[:, names].reset_index(drop=True)
            feature_digest = fingerprint_feature_blocks(
                candidate.selected_features, training.index, read_block,
                # Legacy serialization cannot project columns physically. Avoid
                # deserializing its entire panel once per small column block.
                block_size=(self.provenance_block_size if panel.storage_format == "parquet"
                            else len(candidate.selected_features)))
        else:
            X = training.loc[:, candidate.selected_features]
            feature_digest = fingerprint(X)
        y = training[schema.target_name]
        provenance = schema.training_provenance
        checks = {
            "columns": (tuple(provenance.columns), candidate.selected_features),
            "rows": (provenance.rows, len(training)),
            "feature_fingerprint": (provenance.feature_fingerprint, feature_digest),
            "target_fingerprint": (provenance.target_fingerprint, fingerprint(y)),
            "index_start": (provenance.index_start, repr(training.index[0])),
            "index_end": (provenance.index_end, repr(training.index[-1])),
        }
        mismatches = [
            f"{name}: saved={saved!r}, reconstructed={actual!r}"
            for name, (saved, actual) in checks.items() if saved != actual
        ]
        if mismatches:
            raise DatasetBuildError(
                "Supervised selection training provenance cannot be reproduced "
                f"for target={schema.target_name}, horizon={schema.horizon}, "
                f"fold={schema.fold_id}. Mismatches: " + "; ".join(mismatches)
            )

    @staticmethod
    def _validate_lineage(
        schemas: tuple[SupervisedSelectionSchema, ...],
    ) -> tuple[ArtifactReference, TargetDatasetReference]:
        feature_references = {value.source_feature_reference for value in schemas}
        target_references = {value.target_reference for value in schemas}
        if len(feature_references) != 1 or len(target_references) != 1:
            raise DatasetBuildError(
                "All supervised schemas in one build must share feature and target generations."
            )
        return next(iter(feature_references)), next(iter(target_references))

    def _validate_coverage(
        self,
        schemas: tuple[SupervisedSelectionSchema, ...],
        target_schema: TargetNameSchema,
    ) -> None:
        observed_horizons = tuple(sorted({value.horizon for value in schemas}))
        if (
            observed_horizons != self.config.horizons
            or target_schema.config.horizons != self.config.horizons
        ):
            raise DatasetBuildError(
                "Selection, target, and configured horizons must match exactly."
            )
        required_targets = set(target_schema.all_target_columns)
        for horizon in observed_horizons:
            horizon_values = [value for value in schemas if value.horizon == horizon]
            fold_ids = tuple(sorted({value.fold_id for value in horizon_values}))
            if fold_ids != tuple(range(len(fold_ids))):
                raise DatasetBuildError(
                    f"Horizon {horizon} supervised folds must be contiguous from zero."
                )
            representative_folds = tuple(
                next(value.fold for value in horizon_values if value.fold_id == fold_id)
                for fold_id in fold_ids
            )
            WalkForwardPlan(horizon=horizon, folds=representative_folds)
            for fold_id in fold_ids:
                fold_values = [
                    value for value in horizon_values if value.fold_id == fold_id
                ]
                observed_targets = {value.target_name for value in fold_values}
                if observed_targets != required_targets:
                    missing = sorted(required_targets.difference(observed_targets))
                    extra = sorted(observed_targets.difference(required_targets))
                    raise DatasetBuildError(
                        f"Incomplete supervised coverage for horizon={horizon}, "
                        f"fold={fold_id}; missing={missing}, extra={extra}."
                    )
                fingerprints = {value.fold.data_fingerprint for value in fold_values}
                if len(fingerprints) != 1:
                    raise DatasetBuildError(
                        f"Targets disagree on the fold for horizon={horizon}, fold={fold_id}."
                    )
                classification = set(
                    target_schema.for_horizon(horizon).classification
                )
                for value in fold_values:
                    if value.target_name == TARGET_RELEVANCE:
                        expected_task = "ranking"
                    elif value.target_name in classification:
                        expected_task = "classification"
                    else:
                        expected_task = "regression"
                    if value.prediction_task != expected_task:
                        raise DatasetBuildError(
                            f"Selection task is invalid for {value.target_name!r}."
                        )

    @staticmethod
    def _implementation_fingerprint() -> str:
        digest = sha256()
        root = Path(__file__).resolve().parent
        for name in (
            "supervised_dataset.py",
            "observation_plans.py",
            "feature_provenance.py",
            "reuse_reports.py",
            "model_contracts.py",
            "model_materializer.py",
            "model_artifact.py",
            "leakage.py",
            "ranking_groups.py",
            "contracts.py",
        ):
            digest.update(name.encode("utf-8"))
            digest.update((root / name).read_bytes())
        # Reuse must also invalidate when shared join/split/dataset semantics change.
        for path in sorted((root.parent / "validation").glob("*.py")):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        for name in ("core/dataset.py", "core/cache.py", "feature_selection/sampling.py"):
            digest.update(name.encode("utf-8"))
            digest.update((root.parent / name).read_bytes())
        return digest.hexdigest()
