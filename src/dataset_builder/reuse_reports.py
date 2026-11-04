"""Restore checksum-protected lightweight build audits without loading matrices."""
import json

from src.core.artifacts import ArtifactManifest
from src.core.exceptions import ArtifactContractError
from src.validation import FeatureTargetJoinReport
from .leakage import LeakageAuditReport, SplitLeakageSummary
from .model_contracts import ModelDatasetKey
from .model_materializer import TargetFoldMaterializationReport


def restore_build_reports(manifest: ArtifactManifest) -> tuple[
    FeatureTargetJoinReport, LeakageAuditReport, TargetFoldMaterializationReport
]:
    """Rehydrate typed reports and check their connection to persisted identity."""
    try:
        join, leakage, material = json.loads(manifest.attributes["build_reports_json"])
        join["symbols"] = tuple(join["symbols"])
        join["horizons"] = tuple(join["horizons"])
        joined = FeatureTargetJoinReport(**join)
        for split in ("train", "validation", "test"):
            leakage[split] = SplitLeakageSummary(**leakage[split])
        audited = LeakageAuditReport(**leakage)
        material["key"] = ModelDatasetKey(**material["key"])
        built = TargetFoldMaterializationReport(**material)
        attrs = manifest.attributes
        if (
            built.result_fingerprint != manifest.data_fingerprint
            or built.key != ModelDatasetKey(attrs["target_name"], attrs["horizon"], attrs["fold_id"])
            or audited.horizon != built.key.horizon or audited.fold_id != built.key.fold_id
            or joined.data_fingerprint != attrs["observation_fingerprint"]
            or audited.source_fingerprint != joined.data_fingerprint
            or built.source_fingerprint != audited.result_fingerprint
            or built.feature_count != joined.feature_count
            or built.model_target_name != attrs["model_target_name"]
            or any(getattr(built, f"{split}_rows") > getattr(audited, split).output_rows
                   for split in ("train", "validation", "test"))
            or sum((built.train_rows, built.validation_rows, built.test_rows)) != manifest.rows
        ):
            raise ValueError("Build audit lineage differs from manifest")
        return joined, audited, built
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactContractError("Invalid persisted dataset build reports") from error
