"""Orchestrate both explicit selection stages across plans and targets."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, Sequence

from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference
from src.core.cache import fingerprint
from src.core.provenance import configuration_fingerprint
from src.core.run_manifest import RunManifestStore, RunManifest, RunStage, RunOutput, RunReference
from src.core.exceptions import ArtifactContractError
from .artifacts import SupervisedSelectionArtifactReader, UnsupervisedSelectionArtifactReader
from src.targets import PartitionedTargetDatasetReader, TargetDatasetReference, TargetNameSchema
from src.validation import WalkForwardPlan
from src.utils.progress import NullProgressReporter, ProgressReporter
from .progress import operation, reported_run, set_total

from .supervised_coordinator import (
    SupervisedFeatureSelectionCoordinator,
    SupervisedSelectionResult,
)
from .unsupervised_coordinator import (
    UnsupervisedFeatureSelectionCoordinator,
    UnsupervisedSelectionResult,
)


SelectionKey = tuple[str, int, int]


@dataclass(frozen=True, slots=True)
class TwoStageSelectionRunResult:
    """Candidate schemas and every target/horizon/fold final schema."""

    unsupervised: Mapping[str, UnsupervisedSelectionResult]
    supervised: Mapping[SelectionKey, SupervisedSelectionResult]
    feature_reference: ArtifactReference
    target_reference: TargetDatasetReference
    run_reference: RunReference | None = None

    def __post_init__(self) -> None:
        if not self.unsupervised or not self.supervised:
            raise ValueError("Both selection stages must produce results.")
        object.__setattr__(self, "unsupervised", MappingProxyType(dict(self.unsupervised)))
        object.__setattr__(self, "supervised", MappingProxyType(dict(self.supervised)))


class TwoStageFeatureSelectionCoordinator:
    """Run unsupervised candidates once, then every requested supervised fit."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        unsupervised: UnsupervisedFeatureSelectionCoordinator | None = None,
        supervised: SupervisedFeatureSelectionCoordinator | None = None,
        target_reader: PartitionedTargetDatasetReader | None = None,
        progress: ProgressReporter | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be a Paths instance.")
        self.paths = paths
        self.run_store = RunManifestStore(
            paths.data_dir, Path(paths.feature_data_dir) / "selected_features" / "runs"
        )
        self.progress = progress if progress is not None else NullProgressReporter()
        if not isinstance(self.progress, ProgressReporter):
            raise TypeError("progress must implement ProgressReporter.report")
        self.unsupervised = unsupervised or UnsupervisedFeatureSelectionCoordinator(paths)
        self.supervised = supervised or SupervisedFeatureSelectionCoordinator(paths)
        self.target_reader = target_reader or self.supervised.target_reader
        roots = (
            self.unsupervised.paths.data_dir,
            self.supervised.paths.data_dir,
            self.target_reader.paths.data_dir,
        )
        if any(root != paths.data_dir for root in roots):
            raise ValueError("All coordinators must share the configured data root.")

    @reported_run
    def run(
        self,
        *,
        plans: Sequence[WalkForwardPlan],
        target_names: Sequence[str] | None = None,
        feature_reference: ArtifactReference | None = None,
        target_reference: TargetDatasetReference | None = None,
    ) -> TwoStageSelectionRunResult:
        normalized_plans = tuple(plans)
        if not normalized_plans or any(
            not isinstance(plan, WalkForwardPlan) for plan in normalized_plans
        ):
            raise ValueError("plans must contain WalkForwardPlan values.")
        horizons = tuple(plan.horizon for plan in normalized_plans)
        if len(set(horizons)) != len(horizons):
            raise ValueError("plans cannot repeat a horizon.")
        resolved_feature = feature_reference or self.unsupervised.feature_reader.latest()
        resolved_target = target_reference or self.target_reader.latest_reference(
            self.supervised.config.target_dataset_name
        )
        operation("reading target artifact")
        target_set = self.target_reader.read_reference(resolved_target)
        operation("verifying feature artifact")
        panel = self.unsupervised.feature_reader.open_verified(resolved_feature)
        schema = TargetNameSchema(target_set.config)
        names = (
            tuple(schema.all_target_columns)
            if target_names is None
            else tuple(str(value).strip() for value in target_names)
        )
        if not names or any(not value for value in names) or len(set(names)) != len(names):
            raise ValueError("target_names must be non-empty and unique.")
        unknown = sorted(set(names).difference(schema.all_target_columns))
        if unknown:
            raise ValueError(f"Unsupported target names: {unknown}.")

        set_total(sum(len(plan.folds) for plan in normalized_plans) * len(names))
        candidate_results: dict[str, UnsupervisedSelectionResult] = {}
        supervised_results: dict[SelectionKey, SupervisedSelectionResult] = {}
        for plan in sorted(normalized_plans, key=lambda value: value.horizon):
            for fold in plan.folds:
                training_key = fingerprint(
                    fold.train_dates.astype("int64").to_numpy()
                )
                if training_key not in candidate_results:
                    candidate_results[training_key] = self.unsupervised.run(
                        training_dates=fold.train_dates,
                        panel=panel,
                        feature_reference=resolved_feature,
                        training_id=f"train-{training_key[:16]}",
                        selection_name=f"train-{training_key[:16]}",
                    )
                candidate_reference = candidate_results[
                    training_key
                ].write_result.schema.reference
                operation(f"preparing supervised training data: horizon={fold.horizon}, fold={fold.fold_id}")
                prepared = self.supervised.prepare(
                    fold=fold,
                    candidate_reference=candidate_reference,
                    target_reference=resolved_target,
                    target_set=target_set,
                    panel=panel,
                )
                fold_results = self.supervised.run_prepared_many(
                    prepared,
                    target_names=names,
                )
                if set(fold_results) != set(names):
                    raise ArtifactContractError("Supervised results differ from requested targets.")
                for target_name in names:
                    key = (target_name, fold.horizon, fold.fold_id)
                    supervised_results[key] = fold_results[target_name]
                del prepared
        operation("verifying and publishing completed selection run")
        expected = {(name, fold.horizon, fold.fold_id): fold
                    for plan in normalized_plans for fold in plan.folds for name in names}
        if set(supervised_results) != set(expected):
            raise ArtifactContractError("Selection run does not cover its requested schema keys.")
        candidates = {key: value.write_result.schema.reference
                      for key, value in candidate_results.items()}
        candidate_reader = UnsupervisedSelectionArtifactReader(self.paths)
        for ref in candidates.values():
            if candidate_reader.read(ref).source_feature_reference != resolved_feature:
                raise ArtifactContractError("Candidate source differs from selection run.")
        final_reader = SupervisedSelectionArtifactReader(self.paths)
        outputs = {}
        for key, value in sorted(supervised_results.items()):
            saved = final_reader.read(value.write_result.schema.reference)
            if ((saved.target_name, saved.horizon, saved.fold_id) != key
                    or saved.fold.data_fingerprint != expected[key].data_fingerprint
                    or saved.source_feature_reference != resolved_feature
                    or saved.target_reference != resolved_target
                    or saved.candidate_reference not in candidates.values()):
                raise ArtifactContractError("Supervised schema lineage differs from selection run.")
            outputs[json.dumps(key, separators=(",", ":"))] = RunOutput.artifact(saved.reference)
        feature_manifest = resolved_feature.load(self.paths.data_dir)
        symbols = tuple(ref.name for ref in feature_manifest.source_artifacts)
        manifest = RunManifest(
            workflow="feature_selection",
            expected_stages=("inputs", "unsupervised_selection", "supervised_selection"),
            stages=(
                RunStage("inputs", {
                    "features": RunOutput.artifact(resolved_feature),
                    "targets": RunOutput(asdict(resolved_target)),
                }),
                RunStage("unsupervised_selection", {
                    key: RunOutput.artifact(ref) for key, ref in candidates.items()
                }),
                RunStage("supervised_selection", outputs),
            ),
            symbols=symbols,
            configuration_fingerprint=fingerprint({
                "unsupervised": configuration_fingerprint(self.unsupervised.config),
                "supervised": configuration_fingerprint(self.supervised.config),
                "folds": sorted({fold.data_fingerprint for fold in expected.values()}),
                "targets": sorted(names),
            }),
            code_version=fingerprint(Path(__file__).read_bytes()),
            details={"schema_keys_json": json.dumps(sorted(expected)),
                     "schema_count": str(len(expected))},
        )
        run_reference = self.run_store.publish(manifest)
        return TwoStageSelectionRunResult(
            candidate_results,
            supervised_results,
            resolved_feature,
            resolved_target,
            run_reference,
        )
