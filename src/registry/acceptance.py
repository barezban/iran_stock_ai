"""Fail-closed production-candidate gates without in-sample model evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Protocol, cast

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.backtest import BacktestArtifactReader, BacktestRunReference
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.core.provenance import configuration_fingerprint
from src.evaluation import (
    AcceptancePhase,
    AcceptanceStatus,
    EvaluationArtifactReader,
)
from src.features import CrossSectionalArtifactReader, FeatureSet

from src.models.classification import BinaryXGBoostClassifierAdapter
from src.models.contracts import ModelFamily
from src.models.quantile import JointQuantileXGBoostAdapter
from src.models.ranking import XGBoostNDCGRankerAdapter
from src.refit import (
    LoadedProductionModel,
    ProductionModelArtifactReader,
    ProductionModelKey,
)
from .contracts import (
    BundleValidationReport,
    ProductionModelBundle,
    ProductionModelBundleReference,
    PromotionDecision,
    RegistryDecisionStatus,
)
from .reader import LoadedProductionModelBundle, ProductionModelBundleReader


@dataclass(frozen=True, slots=True)
class BacktestAcceptanceConfig:
    """Configurable realistic-backtest gates applied to persisted test runs."""

    minimum_sessions: int = 2
    minimum_closed_trades: int = 0
    minimum_total_return: float | None = None
    maximum_drawdown: float | None = None
    minimum_sharpe_ratio: float | None = None
    minimum_information_ratio: float | None = None
    require_test_partition: bool = True

    def __post_init__(self) -> None:
        for name in ("minimum_sessions", "minimum_closed_trades"):
            value = getattr(self, name)
            minimum = 2 if name == "minimum_sessions" else 0
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        for name in (
            "minimum_total_return",
            "maximum_drawdown",
            "minimum_sharpe_ratio",
            "minimum_information_ratio",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be finite or None.")
            if value is not None:
                object.__setattr__(self, name, float(value))
        if (
            self.maximum_drawdown is not None
            and not 0.0 <= self.maximum_drawdown <= 1.0
        ):
            raise ValueError("maximum_drawdown must lie within [0, 1].")
        if not isinstance(self.require_test_partition, bool):
            raise TypeError("require_test_partition must be boolean.")


@dataclass(frozen=True, slots=True)
class CandidateAcceptanceConfig:
    """Inference-smoke and evidence policy for candidate promotion eligibility."""

    backtest: BacktestAcceptanceConfig = field(default_factory=BacktestAcceptanceConfig)
    inference_sample_rows: int = 128
    require_independent_temporal_holdout: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.backtest, BacktestAcceptanceConfig):
            raise TypeError("backtest must be BacktestAcceptanceConfig.")
        if (
            not isinstance(self.inference_sample_rows, int)
            or isinstance(self.inference_sample_rows, bool)
            or self.inference_sample_rows <= 0
        ):
            raise ValueError("inference_sample_rows must be a positive integer.")
        if not isinstance(self.require_independent_temporal_holdout, bool):
            raise TypeError("require_independent_temporal_holdout must be boolean.")


@dataclass(frozen=True, slots=True)
class CandidateGateResult:
    """One deterministic promotion gate and its non-performance evidence identity."""

    name: str
    passed: bool
    message: str
    evidence_fingerprint: str
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Gate name must be non-blank.")
        if not isinstance(self.passed, bool):
            raise TypeError("Gate passed must be boolean.")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("Gate message must be non-blank.")
        digest = self.evidence_fingerprint
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(value not in "0123456789abcdef" for value in digest)
        ):
            raise ValueError("evidence_fingerprint must be SHA-256.")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "message", self.message.strip())
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "name": self.name.strip(),
                    "passed": self.passed,
                    "message": self.message.strip(),
                    "evidence": digest,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class ProductionCandidateAcceptanceResult:
    """Promotion decision and auditable gates for one explicit candidate."""

    bundle_reference: ProductionModelBundleReference
    bundle_validation: BundleValidationReport | None
    gates: tuple[CandidateGateResult, ...]
    decision: PromotionDecision
    used_in_sample_performance_metrics: bool = False
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.bundle_reference, ProductionModelBundleReference):
            raise TypeError("bundle_reference must be ProductionModelBundleReference.")
        if self.bundle_validation is not None and not isinstance(
            self.bundle_validation, BundleValidationReport
        ):
            raise TypeError("bundle_validation must be BundleValidationReport or None.")
        gates = tuple(self.gates)
        if (
            not gates
            or any(not isinstance(value, CandidateGateResult) for value in gates)
            or len({value.name for value in gates}) != len(gates)
        ):
            raise ValueError("gates must contain unique CandidateGateResult values.")
        if not isinstance(self.decision, PromotionDecision):
            raise TypeError("decision must be PromotionDecision.")
        if self.decision.bundle_reference != self.bundle_reference:
            raise ArtifactContractError(
                "Decision differs from its candidate reference."
            )
        approved = all(value.passed for value in gates)
        if approved != (self.decision.status is RegistryDecisionStatus.APPROVED):
            raise ArtifactContractError(
                "Decision status differs from its gate results."
            )
        if self.used_in_sample_performance_metrics:
            raise ArtifactContractError(
                "Production acceptance cannot use refit in-sample performance metrics."
            )
        object.__setattr__(self, "gates", gates)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "bundle": self.bundle_reference.data_fingerprint,
                    "validation": (
                        self.bundle_validation.data_fingerprint
                        if self.bundle_validation is not None
                        else None
                    ),
                    "gates": tuple(value.data_fingerprint for value in gates),
                    "decision": self.decision.data_fingerprint,
                    "used_in_sample_metrics": False,
                }
            ),
        )


class _BundleReader(Protocol):
    def read(
        self, reference: ProductionModelBundleReference
    ) -> LoadedProductionModelBundle: ...


class EvaluatedDatasetSelectionResolver:
    """Resolve the single supervised schema used by an evaluated fold dataset."""

    def __init__(self, paths: Paths = DEFAULT_PATHS) -> None:
        self.data_root = Path(paths.data_dir)

    def resolve(self, dataset_reference: ArtifactReference) -> ArtifactReference:
        manifest = dataset_reference.load(self.data_root, verify_partitions=True)
        candidates = tuple(
            source
            for source in manifest.source_artifacts
            if source.stage is ArtifactStage.FEATURES
            and source.name.startswith("supervised_selection:")
        )
        if len(candidates) != 1:
            raise ArtifactContractError(
                "Evaluated fold dataset must reference one supervised selection."
            )
        return candidates[0]


class _SelectionResolver(Protocol):
    def resolve(self, dataset_reference: ArtifactReference) -> ArtifactReference: ...


class ProductionCandidateAcceptanceGate:
    """Validate promotion eligibility using OOF/backtests plus inference smoke tests."""

    _GATE_NAMES = (
        "bundle_integrity",
        "historical_oof_evaluation",
        "realistic_backtests",
        "evaluated_fold_lineage",
        "bundle_coverage",
        "model_reload_and_schema",
        "classifier_output",
        "quantile_output",
        "ranker_output",
        "temporal_integrity",
        "no_in_sample_performance_evaluation",
    )

    def __init__(
        self,
        config: CandidateAcceptanceConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        bundle_reader: _BundleReader | None = None,
        evaluation_reader: EvaluationArtifactReader | None = None,
        backtest_reader: BacktestArtifactReader | None = None,
        model_reader: ProductionModelArtifactReader | None = None,
        feature_reader: CrossSectionalArtifactReader | None = None,
        selection_resolver: _SelectionResolver | None = None,
    ) -> None:
        self.config = config or CandidateAcceptanceConfig()
        if not isinstance(self.config, CandidateAcceptanceConfig):
            raise TypeError("config must be CandidateAcceptanceConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.bundle_reader = bundle_reader or ProductionModelBundleReader(paths)
        self.evaluation_reader = evaluation_reader or EvaluationArtifactReader(paths)
        self.backtest_reader = backtest_reader or BacktestArtifactReader(paths)
        self.model_reader = model_reader or ProductionModelArtifactReader(paths)
        self.feature_reader = feature_reader or CrossSectionalArtifactReader(paths)
        self.selection_resolver = (
            selection_resolver or EvaluatedDatasetSelectionResolver(paths)
        )

    def evaluate(
        self,
        reference: ProductionModelBundleReference,
        *,
        operator: str = "production-acceptance-gate",
    ) -> ProductionCandidateAcceptanceResult:
        """Evaluate one explicit candidate without scoring its training observations."""
        if not isinstance(reference, ProductionModelBundleReference):
            raise TypeError("reference must be ProductionModelBundleReference.")
        if not isinstance(operator, str) or not operator.strip():
            raise ValueError("operator must be non-blank.")
        try:
            loaded_bundle = self.bundle_reader.read(reference)
        except Exception as error:
            gate = self._gate(
                "bundle_integrity",
                False,
                f"Candidate bundle failed immutable validation: {error}",
                {
                    "reference": reference.data_fingerprint,
                    "error": type(error).__name__,
                },
            )
            return self._result(reference, None, (gate,), operator)

        bundle = loaded_bundle.bundle
        gates: list[CandidateGateResult] = [
            self._gate(
                "bundle_integrity",
                loaded_bundle.validation.valid,
                "Bundle manifest, payloads, lineage, and checksums are valid.",
                loaded_bundle.validation.data_fingerprint,
            ),
            self._gate(
                "bundle_coverage",
                bundle.coverage.complete,
                "Candidate exactly covers every required production model.",
                bundle.coverage.data_fingerprint,
            ),
        ]
        evaluation = self.evaluation_reader.read(bundle.evaluation_reference)
        evaluation_passed = (
            bundle.evaluation_reference.acceptance_status is AcceptanceStatus.PASS
            and evaluation.run.acceptance.phase is AcceptancePhase.FINAL
            and evaluation.run.acceptance.status is AcceptanceStatus.PASS
            and evaluation.run.candidate_acceptance is not None
            and evaluation.run.candidate_acceptance.status is AcceptanceStatus.PASS
            and not evaluation.run.failures
        )
        gates.append(
            self._gate(
                "historical_oof_evaluation",
                evaluation_passed,
                (
                    "Historical validation/test OOF evaluation passed."
                    if evaluation_passed
                    else "Historical OOF evaluation is not a complete final PASS."
                ),
                evaluation.run.data_fingerprint,
            )
        )
        backtest_passed, backtest_evidence, backtest_message = self._backtest_gate(
            bundle
        )
        gates.append(
            self._gate(
                "realistic_backtests",
                backtest_passed,
                backtest_message,
                backtest_evidence,
            )
        )
        lineage_passed, lineage_evidence, lineage_message = self._fold_lineage_gate(
            bundle,
            evaluation.run.inputs.training_run.references,
        )
        gates.append(
            self._gate(
                "evaluated_fold_lineage",
                lineage_passed,
                lineage_message,
                lineage_evidence,
            )
        )
        models = {
            value.key: self.model_reader.read(value)
            for value in bundle.model_references
        }
        features = self.feature_reader.read(bundle.feature_reference)
        inference = self._inference_gates(bundle, models, features)
        gates.extend(inference)
        no_in_sample = not self.config.require_independent_temporal_holdout
        gates.append(
            self._gate(
                "no_in_sample_performance_evaluation",
                no_in_sample,
                (
                    "Refitted models received inference-only smoke checks; predictive "
                    "evidence comes exclusively from OOF evaluation and backtests."
                    if no_in_sample
                    else "An independent temporal holdout was required but the bundle "
                    "contains no holdout excluded from refitting."
                ),
                {
                    "required_independent_holdout": (
                        self.config.require_independent_temporal_holdout
                    ),
                    "in_sample_metrics_used": False,
                },
            )
        )
        ordered = tuple(
            next(value for value in gates if value.name == name)
            for name in self._GATE_NAMES
        )
        return self._result(
            reference,
            loaded_bundle.validation,
            ordered,
            operator,
        )

    def _backtest_gate(
        self,
        bundle: ProductionModelBundle,
    ) -> tuple[bool, str, str]:
        evidence: list[dict[str, object]] = []
        failures: list[str] = []
        policy = self.config.backtest
        for reference in bundle.backtest_references:
            loaded = self.backtest_reader.read(reference)
            portfolio = self._mapping(loaded.payloads.metrics.get("portfolio"))
            trades = self._mapping(loaded.payloads.metrics.get("trades"))
            recorded_acceptance = self._mapping(
                loaded.payloads.metrics.get("acceptance")
            )
            values = {
                "sessions": loaded.run.sessions,
                "closed_trades": self._integer(trades.get("closed_trades")),
                "total_return": self._number(portfolio.get("total_return")),
                "maximum_drawdown": self._number(portfolio.get("maximum_drawdown")),
                "sharpe_ratio": self._optional_number(portfolio.get("sharpe_ratio")),
                "information_ratio": self._optional_number(
                    portfolio.get("information_ratio")
                ),
                "recorded_acceptance_status": str(
                    recorded_acceptance.get("status")
                ),
            }
            evidence.append(
                {
                    "reference": reference.reference.artifact_id,
                    "fingerprint": reference.backtest_fingerprint,
                    "horizon": reference.key.horizon,
                    **values,
                }
            )
            if loaded.run.inputs.evaluation_reference != bundle.evaluation_reference:
                failures.append(f"h{reference.key.horizon}: evaluation lineage differs")
            if values["recorded_acceptance_status"] != "pass":
                failures.append(
                    f"h{reference.key.horizon}: recorded backtest gate is not pass"
                )
            if (
                policy.require_test_partition
                and reference.key.partition.value != "test"
            ):
                failures.append(f"h{reference.key.horizon}: partition is not test")
            if values["sessions"] < policy.minimum_sessions:
                failures.append(f"h{reference.key.horizon}: insufficient sessions")
            if values["closed_trades"] < policy.minimum_closed_trades:
                failures.append(f"h{reference.key.horizon}: insufficient closed trades")
            self._minimum(
                failures, reference, values, "total_return", policy.minimum_total_return
            )
            self._maximum(
                failures, reference, values, "maximum_drawdown", policy.maximum_drawdown
            )
            self._minimum(
                failures, reference, values, "sharpe_ratio", policy.minimum_sharpe_ratio
            )
            self._minimum(
                failures,
                reference,
                values,
                "information_ratio",
                policy.minimum_information_ratio,
            )
        digest = fingerprint(
            {
                "policy": configuration_fingerprint(policy),
                "backtests": tuple(evidence),
                "failures": tuple(failures),
            }
        )
        return (
            not failures,
            digest,
            "All realistic backtests passed configured acceptance rules."
            if not failures
            else "; ".join(failures),
        )

    def _fold_lineage_gate(
        self,
        bundle: ProductionModelBundle,
        trained_references,
    ) -> tuple[bool, str, str]:
        failures: list[str] = []
        evidence: list[dict[str, object]] = []
        parameters = {value.key: value for value in bundle.parameter_sets}
        schemas = {value.key: value for value in bundle.feature_schemas}
        for key in bundle.key.required_model_keys:
            historical = tuple(
                sorted(
                    (
                        value
                        for value in trained_references
                        if self._historical_matches(value.key, key)
                    ),
                    key=lambda value: value.key.fold_id,
                )
            )
            folds = tuple(value.key.fold_id for value in historical)
            expected_models = tuple(value.model_reference for value in historical)
            selections = []
            for value in historical:
                try:
                    selection = self.selection_resolver.resolve(value.dataset_reference)
                except ArtifactContractError:
                    failures.append(
                        f"{key.name}: evaluated fold dataset has invalid selection lineage"
                    )
                else:
                    selections.append(selection)
            parameter = parameters[key]
            schema = schemas[key]
            if (
                not historical
                or parameter.source_fold_ids != folds
                or parameter.source_model_references != expected_models
            ):
                failures.append(f"{key.name}: parameter sources differ from OOF run")
            if (
                schema.source_fold_ids != folds
                or schema.source_selection_references != tuple(selections)
            ):
                failures.append(f"{key.name}: schema sources differ from OOF run")
            evidence.append(
                {
                    "key": key.data_fingerprint,
                    "folds": folds,
                    "models": tuple(value.artifact_id for value in expected_models),
                    "selections": tuple(value.artifact_id for value in selections),
                }
            )
        digest = fingerprint({"evidence": tuple(evidence), "failures": tuple(failures)})
        return (
            not failures,
            digest,
            "Frozen parameters and schemas derive only from the accepted OOF run."
            if not failures
            else "; ".join(failures),
        )

    def _inference_gates(
        self,
        bundle: ProductionModelBundle,
        models: Mapping[ProductionModelKey, LoadedProductionModel],
        feature_set: FeatureSet,
    ) -> tuple[CandidateGateResult, ...]:
        schemas = {value.key: value for value in bundle.feature_schemas}
        frame = feature_set.dataframe
        as_of = pd.Timestamp(bundle.key.refit_key.as_of_date)
        if DATE_COLUMN not in frame:
            raise ArtifactContractError("Canonical feature artifact lacks Date.")
        dates = frame[DATE_COLUMN]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or getattr(dates.dt, "tz", None) is not None
            or not dates.eq(dates.dt.normalize()).all()
        ):
            raise ArtifactContractError("Canonical feature dates are invalid.")
        eligible = frame.loc[dates <= as_of]
        if eligible.empty:
            raise ArtifactContractError(
                "No canonical feature rows exist by refit as-of."
            )
        schema_failures: list[str] = []
        classifier_failures: list[str] = []
        quantile_failures: list[str] = []
        ranker_failures: list[str] = []
        temporal_failures: list[str] = []
        evidence: dict[str, list[object]] = {
            "schemas": [],
            "classifier": [],
            "quantile": [],
            "ranker": [],
            "temporal": [],
        }
        for key in bundle.key.required_model_keys:
            loaded = models[key]
            schema = schemas[key]
            if tuple(loaded.adapter.feature_columns) != schema.feature_columns:
                schema_failures.append(f"{key.name}: fitted feature order differs")
                continue
            missing = set(schema.feature_columns).difference(eligible.columns)
            if missing:
                schema_failures.append(f"{key.name}: canonical features are missing")
                continue
            X = (
                eligible.loc[:, schema.feature_columns]
                .tail(self.config.inference_sample_rows)
                .copy(deep=True)
            )
            observed_dtypes = tuple(str(X[name].dtype) for name in X.columns)
            if observed_dtypes != schema.feature_dtypes:
                schema_failures.append(f"{key.name}: canonical feature dtypes differ")
                continue
            evidence["schemas"].append(
                (
                    key.data_fingerprint,
                    schema.data_fingerprint,
                    tuple(X.columns),
                    len(X),
                )
            )
            try:
                if key.family is ModelFamily.QUANTILE:
                    self._validate_quantile(loaded, X)
                    evidence["quantile"].append(key.data_fingerprint)
                elif key.family is ModelFamily.CLASSIFICATION:
                    self._validate_classifier(loaded, X)
                    evidence["classifier"].append(key.data_fingerprint)
                else:
                    self._validate_ranker(loaded, X)
                    evidence["ranker"].append(key.data_fingerprint)
            except (ArtifactContractError, ValueError) as error:
                failures = {
                    ModelFamily.QUANTILE: quantile_failures,
                    ModelFamily.CLASSIFICATION: classifier_failures,
                    ModelFamily.RANKING: ranker_failures,
                }[key.family]
                failures.append(f"{key.name}: {error}")
            report = loaded.report
            cutoff = pd.Timestamp(report.training_cutoff)
            if (
                report.training_start > cutoff
                or cutoff > as_of
                or cutoff != loaded.reference.training_cutoff
            ):
                temporal_failures.append(f"{key.name}: training dates exceed as-of")
            if key.family is ModelFamily.CLASSIFICATION:
                if (
                    report.base_training_end is None
                    or report.calibration_start is None
                    or report.calibration_end is None
                    or not report.training_start
                    <= report.base_training_end
                    < report.calibration_start
                    <= report.calibration_end
                    <= cutoff
                ):
                    temporal_failures.append(
                        f"{key.name}: classifier calibration chronology is invalid"
                    )
                calibrated = loaded.calibrated_classifier
                if calibrated is None or (
                    calibrated.calibrator.source_validation_fingerprint
                    != report.calibration_observation_fingerprint
                ):
                    temporal_failures.append(
                        f"{key.name}: calibrator observation lineage differs"
                    )
            evidence["temporal"].append(
                (
                    key.data_fingerprint,
                    report.training_start,
                    cutoff,
                    report.base_training_end,
                    report.calibration_start,
                    report.calibration_end,
                )
            )
        return (
            self._list_gate(
                "model_reload_and_schema", schema_failures, evidence["schemas"]
            ),
            self._list_gate(
                "classifier_output", classifier_failures, evidence["classifier"]
            ),
            self._list_gate("quantile_output", quantile_failures, evidence["quantile"]),
            self._list_gate("ranker_output", ranker_failures, evidence["ranker"]),
            self._list_gate(
                "temporal_integrity", temporal_failures, evidence["temporal"]
            ),
        )

    @staticmethod
    def _validate_classifier(loaded: LoadedProductionModel, X: pd.DataFrame) -> None:
        if (
            not isinstance(loaded.adapter, BinaryXGBoostClassifierAdapter)
            or loaded.calibrated_classifier is None
        ):
            raise ArtifactContractError("classifier/calibrator type is invalid")
        probability = loaded.calibrated_classifier.predict_probability(X)
        if (
            probability.shape != (len(X),)
            or not np.isfinite(probability).all()
            or ((probability < 0.0) | (probability > 1.0)).any()
        ):
            raise ArtifactContractError("calibrated probabilities are invalid")

    @staticmethod
    def _validate_quantile(loaded: LoadedProductionModel, X: pd.DataFrame) -> None:
        if not isinstance(loaded.adapter, JointQuantileXGBoostAdapter):
            raise ArtifactContractError("quantile adapter type is invalid")
        prediction = loaded.adapter.predict_quantiles(X)
        raw = prediction.raw_values.to_numpy(dtype=np.float64)
        values = prediction.values.to_numpy(dtype=np.float64)
        differences = np.diff(raw, axis=1)
        crossings = int((differences < 0.0).any(axis=1).sum())
        violation = float(np.maximum(-differences, 0.0).max(initial=0.0))
        if (
            raw.shape != values.shape
            or raw.shape != (len(X), len(loaded.adapter.model_key.quantiles))
            or not np.isfinite(raw).all()
            or not np.isfinite(values).all()
            or prediction.raw_crossing_rows != crossings
            or not math.isclose(
                prediction.maximum_raw_violation,
                violation,
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
        ):
            raise ArtifactContractError("raw quantile preservation is invalid")
        if loaded.adapter.crossing_policy == "report":
            if prediction.projected or not np.array_equal(raw, values):
                raise ArtifactContractError("report-only crossing policy was altered")
        elif loaded.adapter.crossing_policy == "report_and_project":
            if not prediction.projected or (np.diff(values, axis=1) < -1e-12).any():
                raise ArtifactContractError("quantile crossing projection is invalid")
        else:  # pragma: no cover - adapter constructor rejects this
            raise ArtifactContractError("quantile crossing policy is unsupported")

    @staticmethod
    def _validate_ranker(loaded: LoadedProductionModel, X: pd.DataFrame) -> None:
        if not isinstance(loaded.adapter, XGBoostNDCGRankerAdapter):
            raise ArtifactContractError("ranking adapter type is invalid")
        score = loaded.adapter.predict_score(X)
        if score.shape != (len(X),) or not np.isfinite(score).all():
            raise ArtifactContractError("ranking scores are invalid")

    @staticmethod
    def _historical_matches(historical, production: ProductionModelKey) -> bool:
        return (
            historical.family is production.family
            and historical.target_name == production.target_name
            and historical.horizon == production.horizon
            and historical.backend is production.backend
            and historical.quantiles == production.quantiles
        )

    @staticmethod
    def _mapping(value: object) -> Mapping[str, object]:
        if not isinstance(value, Mapping):
            raise ArtifactContractError("Backtest metric section is invalid.")
        return value

    @staticmethod
    def _integer(value: object) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ArtifactContractError("Backtest count metric is invalid.")
        return value

    @staticmethod
    def _number(value: object) -> float:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ArtifactContractError("Backtest numeric metric is invalid.")
        return float(value)

    @classmethod
    def _optional_number(cls, value: object) -> float | None:
        return None if value is None else cls._number(value)

    @staticmethod
    def _minimum(
        failures: list[str],
        reference: BacktestRunReference,
        values: Mapping[str, object],
        metric: str,
        threshold: float | None,
    ) -> None:
        if threshold is not None and (
            values[metric] is None or float(cast(float, values[metric])) < threshold
        ):
            failures.append(f"h{reference.key.horizon}: {metric} below threshold")

    @staticmethod
    def _maximum(
        failures: list[str],
        reference: BacktestRunReference,
        values: Mapping[str, object],
        metric: str,
        threshold: float | None,
    ) -> None:
        if threshold is not None and (
            values[metric] is None or float(cast(float, values[metric])) > threshold
        ):
            failures.append(f"h{reference.key.horizon}: {metric} above threshold")

    @staticmethod
    def _gate(
        name: str,
        passed: bool,
        message: str,
        evidence: object,
    ) -> CandidateGateResult:
        digest = evidence if isinstance(evidence, str) else fingerprint(evidence)
        return CandidateGateResult(name, passed, message, digest)

    @classmethod
    def _list_gate(
        cls,
        name: str,
        failures: list[str],
        evidence: object,
    ) -> CandidateGateResult:
        return cls._gate(
            name,
            not failures,
            "Gate passed." if not failures else "; ".join(failures),
            {"evidence": evidence, "failures": tuple(failures)},
        )

    @staticmethod
    def _result(
        reference: ProductionModelBundleReference,
        validation: BundleValidationReport | None,
        gates: tuple[CandidateGateResult, ...],
        operator: str,
    ) -> ProductionCandidateAcceptanceResult:
        failures = tuple(value.message for value in gates if not value.passed)
        validation_fingerprint = fingerprint(
            {
                "bundle_validation": (
                    validation.data_fingerprint if validation is not None else None
                ),
                "gates": tuple(value.data_fingerprint for value in gates),
                "operator": operator.strip(),
            }
        )
        decision = PromotionDecision(
            bundle_reference=reference,
            validation_fingerprint=validation_fingerprint,
            status=(
                RegistryDecisionStatus.REJECTED
                if failures
                else RegistryDecisionStatus.APPROVED
            ),
            gates=tuple(value.name for value in gates),
            failures=failures,
            decided_at_utc=pd.Timestamp.now(tz="UTC").to_pydatetime(),
        )
        return ProductionCandidateAcceptanceResult(
            bundle_reference=reference,
            bundle_validation=validation,
            gates=gates,
            decision=decision,
        )


__all__ = [
    "BacktestAcceptanceConfig",
    "CandidateAcceptanceConfig",
    "CandidateGateResult",
    "EvaluatedDatasetSelectionResolver",
    "ProductionCandidateAcceptanceGate",
    "ProductionCandidateAcceptanceResult",
]
