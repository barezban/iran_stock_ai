"""Atomic, checksum-verified persistence for realistic portfolio backtests.

The writer publishes immutable generations below ``data/backtests/runs``.  A
generation becomes visible only after every payload and its manifest have been
fsynced and atomically renamed.  ``LATEST.json`` is an activation pointer, not
the artifact itself, so an interrupted publication cannot expose a partial run.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import (
    ArtifactColumn,
    ArtifactManifest,
    ArtifactPartition,
    ArtifactReference,
    ArtifactStage,
    sha256_file,
)
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.evaluation import AcceptanceStatus

from .acceptance import BacktestAcceptanceResult
from .contracts import (
    BACKTEST_ARTIFACT_SCHEMA_VERSION,
    BACKTEST_PAYLOAD_NAMES,
    BacktestInputBundle,
    BacktestKey,
    BacktestRun,
    BacktestRunReference,
)
from .diagnostics import BacktestAnalyticsResult
from .metrics import DAILY_PORTFOLIO_COLUMNS, TRADE_COLUMNS
from .portfolio_simulator import PortfolioSimulationResult


BACKTEST_ARTIFACT_FORMAT_VERSION = "1"
SUMMARY_PAYLOAD = "summary.json"
METRICS_PAYLOAD = "metrics.json"
DIAGNOSTICS_PAYLOAD = "diagnostics.json"
TABLE_PAYLOADS = tuple(
    f"{name}.parquet"
    for name in BACKTEST_PAYLOAD_NAMES
    if name not in {"metrics", "diagnostics"}
)
BACKTEST_ARTIFACT_PAYLOADS = (
    SUMMARY_PAYLOAD,
    *TABLE_PAYLOADS,
    METRICS_PAYLOAD,
    DIAGNOSTICS_PAYLOAD,
)

ORDER_COLUMNS = (
    "OrderId",
    SYMBOL_COLUMN,
    "CohortId",
    "Kind",
    "Side",
    "CreatedDate",
    "EarliestExecutionDate",
    "RequestedQuantity",
    "PriceColumn",
    "TimeToLiveSessions",
    "Currency",
    "ExecutionEvent",
    "PinnedReferencePrice",
    "SourceFingerprint",
    "OrderFingerprint",
)
FILL_COLUMNS = (
    "FillId",
    "OrderId",
    SYMBOL_COLUMN,
    "CohortId",
    "Kind",
    "Side",
    "ExecutionEvent",
    "ExecutionDate",
    "Quantity",
    "ReferencePrice",
    "ExecutionPrice",
    "ReferenceNotional",
    "ExecutionNotional",
    "VolumeParticipation",
    "ValueParticipation",
    "Brokerage",
    "ExchangeFees",
    "Taxes",
    "SlippageCost",
    "ExplicitCost",
    "TotalCost",
    "EffectiveCostBps",
    "NetCashFlow",
    "ScheduleName",
    "ScheduleFingerprint",
    "ConstraintFingerprint",
    "FillFingerprint",
)
POSITION_COLUMNS = (
    DATE_COLUMN,
    "PositionId",
    SYMBOL_COLUMN,
    "CohortId",
    "Horizon",
    "EntryDate",
    "Quantity",
    "CostBasis",
    "AverageCost",
    "MarkPrice",
    "MarketValue",
    "UnrealizedPnL",
    "LastMarkDate",
    "SourceFingerprint",
    "PositionFingerprint",
)
EXPOSURE_COLUMNS = (
    DATE_COLUMN,
    SYMBOL_COLUMN,
    "MarketValue",
    "PortfolioWeight",
    "LotCount",
)


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _json_value(value: object) -> object:
    """Return deterministic strict-JSON values for identities and payloads."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (float, np.floating)):
        normalized = float(value)
        return None if not math.isfinite(normalized) else normalized
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, ArtifactReference):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if value is pd.NA or value is pd.NaT:
        return None
    raise TypeError(f"Unsupported persisted value: {type(value).__name__}.")


def _contract_payload(value: object) -> dict[str, object]:
    """Serialize public fields of one immutable metric/report contract."""
    return {
        item.name: _json_value(getattr(value, item.name))
        for item in fields(value)  # type: ignore[arg-type]
        if item.name != "data_fingerprint"
    } | {"data_fingerprint": getattr(value, "data_fingerprint")}


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    """Fingerprint tabular values independently from Parquet dtype restoration."""
    return fingerprint(
        {
            "columns": tuple(str(value) for value in frame.columns),
            "records": _json_value(frame.to_dict(orient="records")),
        }
    )


def _json_fingerprint(payload: Mapping[str, object]) -> str:
    return fingerprint(_json_value(payload))


@dataclass(frozen=True, slots=True)
class BacktestArtifactPayloads:
    """Canonical materialized payloads belonging to one backtest run."""

    daily_portfolio: pd.DataFrame
    orders: pd.DataFrame
    fills: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    exposures: pd.DataFrame
    metrics: Mapping[str, object]
    diagnostics: Mapping[str, object]

    def __post_init__(self) -> None:
        expected_columns = {
            "daily_portfolio": DAILY_PORTFOLIO_COLUMNS,
            "orders": ORDER_COLUMNS,
            "fills": FILL_COLUMNS,
            "trades": TRADE_COLUMNS,
            "positions": POSITION_COLUMNS,
            "exposures": EXPOSURE_COLUMNS,
        }
        for name in BACKTEST_PAYLOAD_NAMES[:6]:
            value = getattr(self, name)
            if not isinstance(value, pd.DataFrame):
                raise TypeError(f"{name} must be a pandas DataFrame.")
            if tuple(value.columns) != tuple(expected_columns[name]):
                raise ArtifactContractError(
                    f"{name} columns differ from the canonical artifact schema."
                )
            object.__setattr__(self, name, value.copy(deep=True))
        for name in ("metrics", "diagnostics"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping.")
            normalized = cast(dict[str, object], _json_value(dict(value)))
            object.__setattr__(self, name, normalized)
        if set(self.metrics) != {
            "portfolio",
            "trades",
            "execution",
            "capacity",
            "execution_reasons",
            "acceptance",
            "lineage",
        }:
            raise ArtifactContractError("metrics payload has an invalid schema.")
        if set(self.diagnostics) != {"regime", "sector", "lineage"}:
            raise ArtifactContractError("diagnostics payload has an invalid schema.")

    @property
    def payload_fingerprints(self) -> dict[str, str]:
        """Return semantic identities for every canonical payload."""
        return {
            name: (
                _frame_fingerprint(getattr(self, name))
                if name not in {"metrics", "diagnostics"}
                else _json_fingerprint(getattr(self, name))
            )
            for name in BACKTEST_PAYLOAD_NAMES
        }

    @classmethod
    def from_results(
        cls,
        simulation: PortfolioSimulationResult,
        analytics: BacktestAnalyticsResult,
        acceptance: BacktestAcceptanceResult | None = None,
    ) -> BacktestArtifactPayloads:
        """Materialize the canonical publication payloads from engine outputs."""
        if not isinstance(simulation, PortfolioSimulationResult):
            raise TypeError("simulation must be PortfolioSimulationResult.")
        if not isinstance(analytics, BacktestAnalyticsResult):
            raise TypeError("analytics must be BacktestAnalyticsResult.")
        if simulation.key != analytics.key:
            raise ArtifactContractError("Simulation and analytics keys differ.")
        if analytics.metrics.simulation_fingerprint != simulation.data_fingerprint:
            raise ArtifactContractError("Analytics do not reference this simulation.")
        return cls(
            daily_portfolio=analytics.metrics.daily,
            orders=_orders_frame(simulation),
            fills=_fills_frame(simulation),
            trades=analytics.metrics.trade_records,
            positions=_positions_frame(simulation),
            exposures=_exposures_frame(simulation),
            metrics=_metrics_payload(analytics, acceptance),
            diagnostics=_diagnostics_payload(analytics),
        )


@dataclass(frozen=True, slots=True)
class BacktestArtifactWriteResult:
    """Result of publishing or reusing one immutable generation."""

    artifact_dir: Path
    manifest_path: Path
    manifest: ArtifactManifest
    reference: BacktestRunReference
    run: BacktestRun
    reused: bool

    def __post_init__(self) -> None:
        if self.reference.reference.artifact_id != self.manifest.artifact_id:
            raise ValueError("Backtest manifest and reference differ.")
        if self.reference.backtest_fingerprint != self.run.data_fingerprint:
            raise ValueError("Backtest reference and run differ.")


@dataclass(frozen=True, slots=True)
class BacktestArtifactBundle:
    """Checksum-verified backtest run and its canonical payloads."""

    run: BacktestRun
    payloads: BacktestArtifactPayloads
    manifest: ArtifactManifest
    reference: BacktestRunReference

    def __post_init__(self) -> None:
        if self.manifest.data_fingerprint != self.run.data_fingerprint:
            raise ValueError("Manifest and loaded run differ.")
        if self.reference.backtest_fingerprint != self.run.data_fingerprint:
            raise ValueError("Reference and loaded run differ.")


def create_backtest_run(
    inputs: BacktestInputBundle,
    payloads: BacktestArtifactPayloads,
) -> BacktestRun:
    """Create the lightweight run identity from validated canonical payloads."""
    if not isinstance(inputs, BacktestInputBundle):
        raise TypeError("inputs must be BacktestInputBundle.")
    if not isinstance(payloads, BacktestArtifactPayloads):
        raise TypeError("payloads must be BacktestArtifactPayloads.")
    daily = payloads.daily_portfolio
    if DATE_COLUMN not in daily or daily.empty:
        raise ArtifactContractError("daily_portfolio must contain non-empty Date values.")
    dates = pd.to_datetime(daily[DATE_COLUMN], errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ArtifactContractError(
            "daily_portfolio dates must be complete, unique and chronological."
        )
    return BacktestRun(
        inputs=inputs,
        start_date=dates.iloc[0],
        end_date=dates.iloc[-1],
        sessions=len(daily),
        order_count=len(payloads.orders),
        fill_count=len(payloads.fills),
        trade_count=len(payloads.trades),
        payload_fingerprints=payloads.payload_fingerprints,
    )


class BacktestArtifactWriter:
    """Publish immutable mixed Parquet/JSON backtest generations atomically."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        parquet_writer: Callable[[pd.DataFrame, Path], None] | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.backtest_data_dir) / "runs"
        self._parquet_writer = parquet_writer or _write_parquet

    def publish(
        self,
        inputs: BacktestInputBundle,
        simulation: PortfolioSimulationResult,
        analytics: BacktestAnalyticsResult,
        *,
        code_version: str,
        acceptance: BacktestAcceptanceResult | None = None,
    ) -> BacktestRunReference:
        """Assemble, publish, and return only the lightweight run reference."""
        if not isinstance(inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if not isinstance(simulation, PortfolioSimulationResult):
            raise TypeError("simulation must be PortfolioSimulationResult.")
        if not isinstance(analytics, BacktestAnalyticsResult):
            raise TypeError("analytics must be BacktestAnalyticsResult.")
        if acceptance is not None and not isinstance(
            acceptance,
            BacktestAcceptanceResult,
        ):
            raise TypeError("acceptance must be BacktestAcceptanceResult.")
        if inputs.key != simulation.key or inputs.key != analytics.key:
            raise ArtifactContractError(
                "Backtest inputs, simulation and analytics keys differ."
            )
        if (
            simulation.report.configuration_fingerprint
            != inputs.configuration_fingerprint
            or analytics.metrics.simulation_fingerprint
            != simulation.data_fingerprint
            or analytics.metrics.market_fingerprint
            != simulation.report.market_fingerprint
            or analytics.diagnostics.simulation_fingerprint
            != simulation.data_fingerprint
            or analytics.diagnostics.market_fingerprint
            != simulation.report.market_fingerprint
        ):
            raise ArtifactContractError(
                "Backtest inputs, simulation and analytics lineage differ."
            )
        if acceptance is not None and (
            acceptance.key != inputs.key
            or acceptance.analytics_fingerprint != analytics.data_fingerprint
            or acceptance.simulation_fingerprint != simulation.data_fingerprint
        ):
            raise ArtifactContractError("Backtest acceptance lineage differs.")
        payloads = BacktestArtifactPayloads.from_results(
            simulation,
            analytics,
            acceptance,
        )
        run = create_backtest_run(inputs, payloads)
        return self.write(run, payloads, code_version=code_version).reference

    def write(
        self,
        run: BacktestRun,
        payloads: BacktestArtifactPayloads,
        *,
        code_version: str,
    ) -> BacktestArtifactWriteResult:
        """Verify lineage and atomically publish one complete generation."""
        if not isinstance(run, BacktestRun):
            raise TypeError("run must be BacktestRun.")
        if not isinstance(payloads, BacktestArtifactPayloads):
            raise TypeError("payloads must be BacktestArtifactPayloads.")
        if not isinstance(code_version, str) or not code_version.strip():
            raise ValueError("code_version cannot be blank.")
        code_version = code_version.strip()
        self._validate_run_payloads(run, payloads)
        self._validate_source_lineage(run.inputs)
        key_root = self.key_root(run.key)
        key_root.mkdir(parents=True, exist_ok=True)
        with self._publication_lock(key_root):
            temporary = Path(tempfile.mkdtemp(prefix=".tmp-", dir=key_root))
            try:
                summary = _encode_run(run)
                partitions = [self._write_json(temporary, SUMMARY_PAYLOAD, summary, 1)]
                for name in BACKTEST_PAYLOAD_NAMES[:6]:
                    partitions.append(
                        self._write_frame(
                            temporary,
                            f"{name}.parquet",
                            getattr(payloads, name),
                        )
                    )
                partitions.extend(
                    (
                        self._write_json(
                            temporary,
                            METRICS_PAYLOAD,
                            payloads.metrics,
                            1,
                        ),
                        self._write_json(
                            temporary,
                            DIAGNOSTICS_PAYLOAD,
                            payloads.diagnostics,
                            1,
                        ),
                    )
                )
                sources = _unique_sources(run.inputs.source_artifacts)
                manifest = ArtifactManifest.create(
                    stage=ArtifactStage.BACKTEST,
                    name=run.key.artifact_name,
                    schema_version=BACKTEST_ARTIFACT_SCHEMA_VERSION,
                    storage_format="parquet+json",
                    format_version=BACKTEST_ARTIFACT_FORMAT_VERSION,
                    producer=type(self).__name__,
                    configuration_fingerprint=(
                        run.inputs.configuration_fingerprint
                    ),
                    data_fingerprint=run.data_fingerprint,
                    code_version=code_version,
                    source_artifacts=sources,
                    columns=_artifact_columns(payloads.daily_portfolio),
                    partitions=tuple(partitions),
                    rows=sum(value.rows for value in partitions),
                    attributes=_manifest_attributes(run, payloads, code_version),
                )
                generation = key_root / manifest.artifact_id
                manifest_path = generation / "manifest.json"
                if generation.exists():
                    result = self._reuse_existing(
                        generation, manifest, run, payloads
                    )
                    self._publish_latest(result.reference, key_root)
                    return result
                temporary_manifest = temporary / "manifest.json"
                temporary_manifest.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(temporary_manifest)
                _fsync_directory(temporary)
                os.replace(temporary, generation)
                _fsync_directory(key_root)
                reference = self._run_reference(manifest, manifest_path, run)
                self._publish_latest(reference, key_root)
                return BacktestArtifactWriteResult(
                    generation,
                    manifest_path,
                    manifest,
                    reference,
                    run,
                    False,
                )
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)

    def key_root(self, key: BacktestKey) -> Path:
        """Return the isolated publication root for one semantic backtest key."""
        if not isinstance(key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        folds = "-".join(str(value) for value in key.fold_ids)
        return (
            self.root
            / f"strategy={key.strategy_name}"
            / f"horizon={key.horizon}"
            / f"partition={key.partition.value}"
            / f"folds={folds}"
        )

    def _validate_run_payloads(
        self,
        run: BacktestRun,
        payloads: BacktestArtifactPayloads,
    ) -> None:
        derived = create_backtest_run(run.inputs, payloads)
        if derived != run or derived.data_fingerprint != run.data_fingerprint:
            raise ArtifactContractError(
                "Backtest payloads differ from the declared run identity."
            )

    def _validate_source_lineage(self, inputs: BacktestInputBundle) -> None:
        data_root = Path(self.paths.data_dir)
        loaded: dict[str, ArtifactManifest] = {}
        for reference in _unique_sources(inputs.source_artifacts):
            loaded[reference.artifact_id] = reference.load(
                data_root,
                verify_partitions=True,
            )
        evaluation = loaded[inputs.evaluation_reference.reference.artifact_id]
        context = loaded[inputs.diagnostic_context_reference.artifact_id]
        if (
            evaluation.stage is not ArtifactStage.EVALUATION
            or evaluation.data_fingerprint
            != inputs.evaluation_reference.evaluation_fingerprint
            or evaluation.attributes.get("acceptance_status")
            != AcceptanceStatus.PASS.value
        ):
            raise ArtifactContractError(
                "Accepted evaluation lineage is inconsistent or unverified."
            )
        if context.stage is not ArtifactStage.FEATURES:
            raise ArtifactContractError(
                "Diagnostic context lineage is not a feature artifact."
            )

    def _write_frame(
        self,
        root: Path,
        name: str,
        frame: pd.DataFrame,
    ) -> ArtifactPartition:
        path = root / name
        try:
            self._parquet_writer(frame, path)
        except (ImportError, ModuleNotFoundError) as error:
            raise ArtifactContractError(
                "Parquet publication requires a working pyarrow or fastparquet "
                "installation."
            ) from error
        _fsync_file(path)
        return ArtifactPartition(
            relative_path=name,
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
            rows=len(frame),
            partition_values={},
        )

    @staticmethod
    def _write_json(
        root: Path,
        name: str,
        value: Mapping[str, object],
        rows: int,
    ) -> ArtifactPartition:
        path = root / name
        path.write_text(
            json.dumps(
                _json_value(value),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        _fsync_file(path)
        return ArtifactPartition(
            relative_path=name,
            sha256=sha256_file(path),
            size_bytes=path.stat().st_size,
            rows=rows,
            partition_values={},
        )

    def _reuse_existing(
        self,
        generation: Path,
        expected: ArtifactManifest,
        run: BacktestRun,
        payloads: BacktestArtifactPayloads,
    ) -> BacktestArtifactWriteResult:
        manifest_path = generation / "manifest.json"
        if not manifest_path.is_file():
            raise ArtifactContractError(
                "Existing backtest generation contains no manifest."
            )
        existing = ArtifactManifest.from_json(manifest_path.read_text("utf-8"))
        existing.verify_partitions(generation)
        existing_identity = existing.to_dict()
        expected_identity = expected.to_dict()
        existing_identity.pop("created_at_utc")
        expected_identity.pop("created_at_utc")
        if existing_identity != expected_identity:
            raise ArtifactContractError("Backtest artifact generation collision.")
        return BacktestArtifactWriteResult(
            generation,
            manifest_path,
            existing,
            self._run_reference(existing, manifest_path, run),
            run,
            True,
        )

    def _run_reference(
        self,
        manifest: ArtifactManifest,
        manifest_path: Path,
        run: BacktestRun,
    ) -> BacktestRunReference:
        reference = manifest.reference(
            manifest_path=manifest_path.relative_to(
                Path(self.paths.data_dir)
            ).as_posix(),
            manifest_sha256=sha256_file(manifest_path),
        )
        return BacktestRunReference(run.key, reference, run.data_fingerprint)

    @contextmanager
    def _publication_lock(self, root: Path) -> Iterator[None]:
        with (root / ".publish.lock").open("a+b") as stream:
            try:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                if "fcntl" in locals():
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _publish_latest(
        self,
        reference: BacktestRunReference,
        root: Path,
    ) -> None:
        descriptor, name = tempfile.mkstemp(
            prefix=".latest-",
            suffix=".json",
            dir=root,
        )
        temporary = Path(name)
        try:
            payload = {
                "key": _encode_key(reference.key),
                "reference": reference.reference.to_dict(),
                "backtest_fingerprint": reference.backtest_fingerprint,
            }
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, root / "LATEST.json")
            _fsync_directory(root)
        finally:
            if temporary.exists():
                temporary.unlink()


class BacktestArtifactReader:
    """Load and verify immutable backtest generations and their payloads."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        parquet_reader: Callable[[Path], pd.DataFrame] | None = None,
    ) -> None:
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.paths = paths
        self.root = Path(paths.backtest_data_dir) / "runs"
        self._parquet_reader = parquet_reader or _read_parquet

    def latest(self, key: BacktestKey) -> BacktestRunReference:
        """Return the atomically activated generation for ``key``."""
        root = BacktestArtifactWriter(self.paths).key_root(key)
        path = root / "LATEST.json"
        if not path.is_file():
            raise ArtifactContractError(f"No latest backtest exists for {key.name}.")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            reference = BacktestRunReference(
                key=_decode_key(cast(Mapping[str, object], value["key"])),
                reference=ArtifactReference(
                    **cast(dict[str, Any], value["reference"])
                ),
                backtest_fingerprint=str(value["backtest_fingerprint"]),
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactContractError("Latest backtest reference is invalid.") from error
        if reference.key != key:
            raise ArtifactContractError("Latest backtest key differs from its path.")
        return reference

    def read(self, reference: BacktestRunReference) -> BacktestArtifactBundle:
        """Checksum-verify, reconstruct, and semantically validate one run."""
        if not isinstance(reference, BacktestRunReference):
            raise TypeError("reference must be BacktestRunReference.")
        data_root = Path(self.paths.data_dir)
        manifest = reference.reference.load(data_root, verify_partitions=True)
        expected_root = BacktestArtifactWriter(self.paths).key_root(reference.key)
        expected_manifest = expected_root / manifest.artifact_id / "manifest.json"
        if (
            reference.reference.resolve(data_root) != expected_manifest
            or manifest.stage is not ArtifactStage.BACKTEST
            or manifest.name != reference.key.artifact_name
            or manifest.schema_version != BACKTEST_ARTIFACT_SCHEMA_VERSION
            or manifest.storage_format != "parquet+json"
            or manifest.format_version != BACKTEST_ARTIFACT_FORMAT_VERSION
            or manifest.attributes.get("artifact_kind") != "portfolio_backtest_run"
            or {value.relative_path for value in manifest.partitions}
            != set(BACKTEST_ARTIFACT_PAYLOADS)
        ):
            raise ArtifactContractError(
                "Reference is not a supported canonical backtest artifact."
            )
        root = expected_manifest.parent
        summary = self._read_json(root / SUMMARY_PAYLOAD)
        run = _decode_run(summary)
        frames: dict[str, pd.DataFrame] = {}
        for name in BACKTEST_PAYLOAD_NAMES[:6]:
            try:
                frames[name] = self._parquet_reader(root / f"{name}.parquet")
            except (ImportError, ModuleNotFoundError) as error:
                raise ArtifactContractError(
                    "Parquet loading requires a working pyarrow or fastparquet "
                    "installation."
                ) from error
        payloads = BacktestArtifactPayloads(
            **frames,
            metrics=self._read_json(root / METRICS_PAYLOAD),
            diagnostics=self._read_json(root / DIAGNOSTICS_PAYLOAD),
        )
        expected_sources = _unique_sources(run.inputs.source_artifacts)
        expected_rows = {
            SUMMARY_PAYLOAD: 1,
            **{
                f"{name}.parquet": len(getattr(payloads, name))
                for name in BACKTEST_PAYLOAD_NAMES[:6]
            },
            METRICS_PAYLOAD: 1,
            DIAGNOSTICS_PAYLOAD: 1,
        }
        actual_rows = {
            value.relative_path: value.rows for value in manifest.partitions
        }
        if (
            run.key != reference.key
            or run.data_fingerprint != reference.backtest_fingerprint
            or manifest.data_fingerprint != run.data_fingerprint
            or manifest.configuration_fingerprint
            != run.inputs.configuration_fingerprint
            or manifest.source_artifacts != expected_sources
            or payloads.payload_fingerprints != dict(run.payload_fingerprints)
            or create_backtest_run(run.inputs, payloads).data_fingerprint
            != run.data_fingerprint
            or actual_rows != expected_rows
            or manifest.rows != sum(expected_rows.values())
            or manifest.attributes.get("backtest_fingerprint")
            != run.data_fingerprint
            or manifest.attributes.get("backtest_key_fingerprint")
            != run.key.data_fingerprint
            or manifest.attributes.get("input_fingerprint")
            != run.inputs.data_fingerprint
        ):
            raise ArtifactContractError(
                "Backtest payload differs from its manifest identity."
            )
        BacktestArtifactWriter(self.paths)._validate_source_lineage(run.inputs)
        return BacktestArtifactBundle(run, payloads, manifest, reference)

    @staticmethod
    def _read_json(path: Path) -> dict[str, object]:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ArtifactContractError(
                f"Backtest payload {path.name!r} is invalid."
            ) from error
        if not isinstance(value, dict):
            raise ArtifactContractError(
                f"Backtest payload {path.name!r} must be a JSON object."
            )
        return cast(dict[str, object], value)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    frame.to_parquet(path, index=False)


def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _orders_frame(simulation: PortfolioSimulationResult) -> pd.DataFrame:
    rows = [
        {
            "OrderId": value.order_id,
            SYMBOL_COLUMN: value.symbol,
            "CohortId": value.cohort_id,
            "Kind": value.kind.value,
            "Side": value.side.value,
            "CreatedDate": value.created_date,
            "EarliestExecutionDate": value.earliest_execution_date,
            "RequestedQuantity": value.requested_quantity,
            "PriceColumn": value.price_column,
            "TimeToLiveSessions": value.time_to_live_sessions,
            "Currency": value.currency,
            "ExecutionEvent": value.execution_event.value,
            "PinnedReferencePrice": value.reference_price,
            "SourceFingerprint": value.source_fingerprint,
            "OrderFingerprint": value.data_fingerprint,
        }
        for value in simulation.orders
    ]
    return pd.DataFrame(rows, columns=ORDER_COLUMNS)


def _fills_frame(simulation: PortfolioSimulationResult) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for value in simulation.fills:
        cost = value.costs
        rows.append(
            {
                "FillId": value.fill_id,
                "OrderId": value.order.order_id,
                SYMBOL_COLUMN: value.order.symbol,
                "CohortId": value.order.cohort_id,
                "Kind": value.order.kind.value,
                "Side": value.order.side.value,
                "ExecutionEvent": cost.request.execution_event.value,
                "ExecutionDate": value.execution_date,
                "Quantity": value.quantity,
                "ReferencePrice": value.reference_price,
                "ExecutionPrice": cost.execution_price,
                "ReferenceNotional": cost.reference_notional,
                "ExecutionNotional": cost.execution_notional,
                "VolumeParticipation": value.volume_participation,
                "ValueParticipation": value.value_participation,
                "Brokerage": cost.brokerage,
                "ExchangeFees": cost.exchange_fees,
                "Taxes": cost.taxes,
                "SlippageCost": cost.slippage_cost,
                "ExplicitCost": cost.explicit_cost,
                "TotalCost": cost.total_cost,
                "EffectiveCostBps": cost.effective_cost_bps,
                "NetCashFlow": cost.net_cash_flow,
                "ScheduleName": cost.schedule_name,
                "ScheduleFingerprint": cost.schedule_fingerprint,
                "ConstraintFingerprint": value.constraint_fingerprint,
                "FillFingerprint": value.data_fingerprint,
            }
        )
    return pd.DataFrame(rows, columns=FILL_COLUMNS)


def _positions_frame(simulation: PortfolioSimulationResult) -> pd.DataFrame:
    rows = [
        {
            DATE_COLUMN: snapshot.snapshot_date,
            "PositionId": position.position_id,
            SYMBOL_COLUMN: position.symbol,
            "CohortId": position.cohort_id,
            "Horizon": position.horizon,
            "EntryDate": position.entry_date,
            "Quantity": position.quantity,
            "CostBasis": position.cost_basis,
            "AverageCost": position.average_cost,
            "MarkPrice": position.mark_price,
            "MarketValue": position.market_value,
            "UnrealizedPnL": position.unrealized_pnl,
            "LastMarkDate": position.last_mark_date,
            "SourceFingerprint": position.source_fingerprint,
            "PositionFingerprint": position.data_fingerprint,
        }
        for snapshot in simulation.snapshots
        for position in snapshot.positions
    ]
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def _exposures_frame(simulation: PortfolioSimulationResult) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for snapshot in simulation.snapshots:
        by_symbol: dict[str, tuple[float, int]] = {}
        for position in snapshot.positions:
            market_value, count = by_symbol.get(position.symbol, (0.0, 0))
            by_symbol[position.symbol] = (
                market_value + position.market_value,
                count + 1,
            )
        for symbol, (market_value, count) in sorted(by_symbol.items()):
            rows.append(
                {
                    DATE_COLUMN: snapshot.snapshot_date,
                    SYMBOL_COLUMN: symbol,
                    "MarketValue": market_value,
                    "PortfolioWeight": (
                        0.0 if snapshot.equity == 0.0 else market_value / snapshot.equity
                    ),
                    "LotCount": count,
                }
            )
    return pd.DataFrame(rows, columns=EXPOSURE_COLUMNS)


def _metrics_payload(
    analytics: BacktestAnalyticsResult,
    acceptance: BacktestAcceptanceResult | None = None,
) -> dict[str, object]:
    metrics = analytics.metrics
    return {
        "portfolio": _contract_payload(metrics.portfolio),
        "trades": _contract_payload(metrics.trades),
        "execution": _contract_payload(metrics.execution),
        "capacity": _contract_payload(metrics.capacity),
        "execution_reasons": cast(
            list[object], _json_value(metrics.execution_reasons.to_dict("records"))
        ),
        "acceptance": (
            {
                "status": "not_evaluated",
                "rules": [],
                "data_fingerprint": None,
            }
            if acceptance is None
            else {
                "status": acceptance.status.value,
                "rules": [
                    _contract_payload(value) for value in acceptance.rules
                ],
                "configuration_fingerprint": (
                    acceptance.configuration_fingerprint
                ),
                "analytics_fingerprint": acceptance.analytics_fingerprint,
                "simulation_fingerprint": acceptance.simulation_fingerprint,
                "data_fingerprint": acceptance.data_fingerprint,
            }
        ),
        "lineage": {
            "simulation_fingerprint": metrics.simulation_fingerprint,
            "benchmark_fingerprint": metrics.benchmark_fingerprint,
            "market_fingerprint": metrics.market_fingerprint,
            "configuration_fingerprint": metrics.configuration_fingerprint,
            "metrics_fingerprint": metrics.data_fingerprint,
        },
    }


def _diagnostics_payload(analytics: BacktestAnalyticsResult) -> dict[str, object]:
    diagnostics = analytics.diagnostics
    return {
        "regime": cast(
            list[object], _json_value(diagnostics.regime.to_dict("records"))
        ),
        "sector": cast(
            list[object], _json_value(diagnostics.sector.to_dict("records"))
        ),
        "lineage": {
            "metrics_fingerprint": diagnostics.metrics_fingerprint,
            "simulation_fingerprint": diagnostics.simulation_fingerprint,
            "market_fingerprint": diagnostics.market_fingerprint,
            "context_fingerprint": diagnostics.context_fingerprint,
            "configuration_fingerprint": diagnostics.configuration_fingerprint,
            "diagnostics_fingerprint": diagnostics.data_fingerprint,
            "analytics_fingerprint": analytics.data_fingerprint,
        },
    }


def _encode_key(key: BacktestKey) -> dict[str, object]:
    return key.to_dict()


def _decode_key(value: Mapping[str, object]) -> BacktestKey:
    return BacktestKey.from_dict(value)


def _encode_inputs(inputs: BacktestInputBundle) -> dict[str, object]:
    return inputs.to_dict()


def _decode_inputs(value: Mapping[str, object]) -> BacktestInputBundle:
    return BacktestInputBundle.from_dict(value)


def _encode_run(run: BacktestRun) -> dict[str, object]:
    return {
        "inputs": _encode_inputs(run.inputs),
        "start_date": run.start_date.isoformat(),
        "end_date": run.end_date.isoformat(),
        "sessions": run.sessions,
        "order_count": run.order_count,
        "fill_count": run.fill_count,
        "trade_count": run.trade_count,
        "payload_fingerprints": dict(run.payload_fingerprints),
        "backtest_fingerprint": run.data_fingerprint,
    }


def _decode_run(value: Mapping[str, object]) -> BacktestRun:
    run = BacktestRun(
        inputs=_decode_inputs(cast(Mapping[str, object], value["inputs"])),
        start_date=str(value["start_date"]),
        end_date=str(value["end_date"]),
        sessions=int(cast(int, value["sessions"])),
        order_count=int(cast(int, value["order_count"])),
        fill_count=int(cast(int, value["fill_count"])),
        trade_count=int(cast(int, value["trade_count"])),
        payload_fingerprints={
            str(name): str(item)
            for name, item in cast(
                Mapping[str, object], value["payload_fingerprints"]
            ).items()
        },
    )
    if run.data_fingerprint != value.get("backtest_fingerprint"):
        raise ArtifactContractError(
            "Persisted backtest summary fingerprint is inconsistent."
        )
    return run


def _unique_sources(
    values: tuple[ArtifactReference, ...],
) -> tuple[ArtifactReference, ...]:
    by_id: dict[str, ArtifactReference] = {}
    for value in values:
        existing = by_id.setdefault(value.artifact_id, value)
        if existing != value:
            raise ArtifactContractError(
                "One source artifact ID resolves to conflicting references."
            )
    return tuple(by_id.values())


def _artifact_columns(frame: pd.DataFrame) -> tuple[ArtifactColumn, ...]:
    return tuple(
        ArtifactColumn(
            name=str(name),
            dtype=str(frame[name].dtype),
            nullable=bool(frame[name].isna().any()),
        )
        for name in frame.columns
    )


def _manifest_attributes(
    run: BacktestRun,
    payloads: BacktestArtifactPayloads,
    code_version: str,
) -> dict[str, object]:
    return {
        "artifact_kind": "portfolio_backtest_run",
        "backtest_fingerprint": run.data_fingerprint,
        "backtest_key_fingerprint": run.key.data_fingerprint,
        "input_fingerprint": run.inputs.data_fingerprint,
        "evaluation_artifact_id": (
            run.inputs.evaluation_reference.reference.artifact_id
        ),
        "evaluation_fingerprint": (
            run.inputs.evaluation_reference.evaluation_fingerprint
        ),
        "diagnostic_context_artifact_id": (
            run.inputs.diagnostic_context_reference.artifact_id
        ),
        "benchmark_artifact_id": (
            None
            if run.inputs.benchmark_reference is None
            else run.inputs.benchmark_reference.artifact_id
        ),
        "processed_market_artifact_count": len(
            run.inputs.processed_market_references
        ),
        "source_artifact_count": len(_unique_sources(run.inputs.source_artifacts)),
        "start_date": run.start_date.date().isoformat(),
        "end_date": run.end_date.date().isoformat(),
        "sessions": run.sessions,
        "order_count": run.order_count,
        "fill_count": run.fill_count,
        "trade_count": run.trade_count,
        "position_rows": len(payloads.positions),
        "exposure_rows": len(payloads.exposures),
        "code_fingerprint": fingerprint(code_version),
        **{
            f"{name}_fingerprint": value
            for name, value in run.payload_fingerprints.items()
        },
    }


__all__ = [
    "BACKTEST_ARTIFACT_FORMAT_VERSION",
    "BACKTEST_ARTIFACT_PAYLOADS",
    "EXPOSURE_COLUMNS",
    "FILL_COLUMNS",
    "ORDER_COLUMNS",
    "POSITION_COLUMNS",
    "BacktestArtifactBundle",
    "BacktestArtifactPayloads",
    "BacktestArtifactReader",
    "BacktestArtifactWriteResult",
    "BacktestArtifactWriter",
    "create_backtest_run",
]
