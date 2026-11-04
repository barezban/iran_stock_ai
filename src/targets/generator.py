"""Unified per-symbol orchestration for complete target generation."""

from __future__ import annotations
from .progress import phase

import logging
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Literal, TypeAlias

import pandas as pd

from src.core.exceptions import CacheCorruptionError, CacheMissError
from src.core.stock_data import StockData

from .binary import BinaryOutcomeGenerator
from .configuration import TargetConfig
from .forward_path import ForwardPathCalculator, ForwardPathInput
from .persistence import TargetPersistence
from .relevance import RelevanceScoreGenerator
from .validation import TargetSet


TargetGenerationStageName: TypeAlias = Literal[
    "cache_load",
    "forward_path",
    "binary_outcomes",
    "relevance_score",
    "target_set_validation",
    "cache_save",
]
TargetCacheStatus: TypeAlias = Literal["disabled", "hit", "miss", "regenerated"]


@dataclass(frozen=True, slots=True)
class TargetGenerationStageReport:
    """Observed output of one target-generation stage."""

    name: TargetGenerationStageName
    rows: int
    columns_before: int
    columns_after: int
    columns_added: tuple[str, ...]
    duration_seconds: float


@dataclass(frozen=True, slots=True)
class TargetGenerationReport:
    """Success or failure summary for one per-symbol target invocation."""

    success: bool
    symbol: str | None
    input_rows: int | None
    output_rows: int | None
    horizons: tuple[int, ...]
    available_rows: int
    unavailable_rows: int
    stages: tuple[TargetGenerationStageReport, ...]
    duration_seconds: float
    schema_version: str
    data_fingerprint: str = ""
    cache_status: TargetCacheStatus = "disabled"
    cache_identity: str = ""
    failed_stage: TargetGenerationStageName | None = None
    error_type: str = ""
    message: str = ""


@dataclass(frozen=True, slots=True)
class TargetGenerationResult:
    """Validated targets together with their generation report."""

    target_set: TargetSet
    report: TargetGenerationReport


class TargetGenerator:
    """Generate all configured targets for one stock.

    The generator is the public orchestration boundary for the ordered target
    lifecycle:

    ``ForwardPathCalculator -> BinaryOutcomeGenerator ->``
    ``RelevanceScoreGenerator -> TargetSet``.

    A generator instance retains only its latest report. Universe execution
    should therefore create one instance per worker rather than sharing one
    mutable report slot across threads.
    """

    def __init__(
        self,
        config: TargetConfig | None = None,
        *,
        logger: logging.Logger | None = None,
        persistence: TargetPersistence | None = None,
    ) -> None:
        self.config = config if config is not None else TargetConfig()
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")
        if logger is not None and not isinstance(logger, logging.Logger):
            raise TypeError("logger must be a logging.Logger when provided.")
        if persistence is not None and not isinstance(persistence, TargetPersistence):
            raise TypeError("persistence must be TargetPersistence when provided.")
        self.logger = logger or logging.getLogger(__name__)
        self.persistence = persistence
        self.forward_path = ForwardPathCalculator(self.config)
        self.binary_outcomes = BinaryOutcomeGenerator(self.config)
        self.relevance_score = RelevanceScoreGenerator(self.config)
        self.last_report: TargetGenerationReport | None = None

    def generate(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None = None,
    ) -> TargetSet:
        """Generate and return a validated complete target set."""
        return self.generate_with_report(data, symbol=symbol).target_set

    def transform(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None = None,
    ) -> TargetSet:
        """Pipeline-compatible alias for :meth:`generate`."""
        return self.generate(data, symbol=symbol)

    def run(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None = None,
    ) -> TargetSet:
        """Execution alias matching other project pipeline boundaries."""
        return self.generate(data, symbol=symbol)

    def generate_with_report(
        self,
        data: ForwardPathInput,
        *,
        symbol: str | None = None,
    ) -> TargetGenerationResult:
        """Generate targets and return the validated data plus audit report."""
        started = perf_counter()
        stage_reports: list[TargetGenerationStageReport] = []
        active_stage: TargetGenerationStageName = "forward_path"
        symbol_hint = self._symbol_hint(data, symbol)
        input_rows = self._input_rows(data)
        cache_status: TargetCacheStatus = "disabled"
        cache_identity = ""
        identity = None

        try:
            if self.persistence is not None and self.persistence.config.enabled:
                active_stage = "cache_load"
                phase("checking validated target cache")
                identity = self.persistence.identity(
                    data,
                    symbol=symbol,
                    target_config=self.config,
                )
                cache_identity = identity.digest
                symbol_hint = identity.name
                if self.persistence.config.refresh_cache:
                    self.persistence.invalidate(identity)
                    cache_status = "regenerated"
                else:
                    cache_started = perf_counter()
                    try:
                        cached = self.persistence.load(
                            identity,
                            symbol=identity.name,
                            target_config=self.config,
                        )
                    except CacheMissError:
                        cache_status = "miss"
                    except (CacheCorruptionError, TypeError, ValueError) as error:
                        self.logger.warning(
                            "Regenerating invalid target cache for %s: %s",
                            identity.name,
                            error,
                        )
                        self.persistence.invalidate(identity)
                        cache_status = "regenerated"
                    else:
                        stage_reports.append(
                            TargetGenerationStageReport(
                                name="cache_load",
                                rows=len(cached),
                                columns_before=0,
                                columns_after=len(cached.dataframe.columns),
                                columns_added=tuple(cached.dataframe.columns),
                                duration_seconds=perf_counter() - cache_started,
                            )
                        )
                        report = TargetGenerationReport(
                            success=True,
                            symbol=cached.symbols[0],
                            input_rows=input_rows,
                            output_rows=len(cached),
                            horizons=cached.horizons,
                            available_rows=cached.available_rows,
                            unavailable_rows=cached.unavailable_rows,
                            stages=tuple(stage_reports),
                            duration_seconds=perf_counter() - started,
                            schema_version=cached.validation.schema_version,
                            data_fingerprint=cached.data_fingerprint,
                            cache_status="hit",
                            cache_identity=cache_identity,
                        )
                        self.last_report = report
                        self.logger.info(
                            "Loaded %d cached target rows for %s in %.3fs.",
                            len(cached),
                            cached.symbols[0],
                            report.duration_seconds,
                        )
                        return TargetGenerationResult(
                            target_set=cached,
                            report=report,
                        )

            active_stage = "forward_path"
            forward = self._run_dataframe_stage(
                "forward_path",
                source=None,
                operation=lambda: self.forward_path.calculate(data, symbol=symbol),
            )
            stage_reports.append(forward.report)

            active_stage = "binary_outcomes"
            binary = self._run_dataframe_stage(
                "binary_outcomes",
                source=forward.frame,
                operation=lambda: self.binary_outcomes.generate(forward.frame),
            )
            stage_reports.append(binary.report)

            active_stage = "relevance_score"
            relevance = self._run_dataframe_stage(
                "relevance_score",
                source=binary.frame,
                operation=lambda: self.relevance_score.generate(binary.frame),
            )
            stage_reports.append(relevance.report)

            active_stage = "target_set_validation"
            phase("validating complete target set")
            validation_started = perf_counter()
            target_set = TargetSet(relevance.frame, self.config)
            stage_reports.append(
                TargetGenerationStageReport(
                    name="target_set_validation",
                    rows=len(target_set),
                    columns_before=len(relevance.frame.columns),
                    columns_after=len(target_set.dataframe.columns),
                    columns_added=(),
                    duration_seconds=perf_counter() - validation_started,
                )
            )
            if len(target_set.symbols) != 1:
                raise ValueError(
                    "Per-symbol TargetGenerator output must contain exactly one symbol."
                )

            if (
                self.persistence is not None
                and self.persistence.config.enabled
                and identity is not None
            ):
                active_stage = "cache_save"
                phase("saving validated target cache")
                save_started = perf_counter()
                self.persistence.save(identity, target_set)
                stage_reports.append(
                    TargetGenerationStageReport(
                        name="cache_save",
                        rows=len(target_set),
                        columns_before=len(target_set.dataframe.columns),
                        columns_after=len(target_set.dataframe.columns),
                        columns_added=(),
                        duration_seconds=perf_counter() - save_started,
                    )
                )
        except Exception as error:
            report = TargetGenerationReport(
                success=False,
                symbol=symbol_hint,
                input_rows=input_rows,
                output_rows=None,
                horizons=self.config.horizons,
                available_rows=0,
                unavailable_rows=0,
                stages=tuple(stage_reports),
                duration_seconds=perf_counter() - started,
                schema_version=self.config.schema_version,
                cache_status=cache_status,
                cache_identity=cache_identity,
                failed_stage=active_stage,
                error_type=type(error).__name__,
                message=str(error),
            )
            self.last_report = report
            self.logger.error(
                "Target generation failed for symbol %r during %s: %s",
                symbol_hint,
                active_stage,
                error,
            )
            raise

        report = TargetGenerationReport(
            success=True,
            symbol=target_set.symbols[0],
            input_rows=input_rows,
            output_rows=len(target_set),
            horizons=target_set.horizons,
            available_rows=target_set.available_rows,
            unavailable_rows=target_set.unavailable_rows,
            stages=tuple(stage_reports),
            duration_seconds=perf_counter() - started,
            schema_version=target_set.validation.schema_version,
            data_fingerprint=target_set.data_fingerprint,
            cache_status=cache_status,
            cache_identity=cache_identity,
        )
        self.last_report = report
        self.logger.info(
            "Generated %d target rows for %s across horizons %s in %.3fs.",
            len(target_set),
            target_set.symbols[0],
            target_set.horizons,
            report.duration_seconds,
        )
        return TargetGenerationResult(target_set=target_set, report=report)

    @staticmethod
    def _symbol_hint(
        data: ForwardPathInput,
        symbol: str | None,
    ) -> str | None:
        candidate = data.symbol if isinstance(data, StockData) else symbol
        if not isinstance(candidate, str):
            return None
        normalized = unicodedata.normalize("NFC", candidate).strip()
        return normalized or None

    @staticmethod
    def _input_rows(data: object) -> int | None:
        if isinstance(data, StockData):
            return len(data)
        if isinstance(data, pd.DataFrame):
            return len(data)
        return None

    @staticmethod
    def _run_dataframe_stage(
        name: Literal["forward_path", "binary_outcomes", "relevance_score"],
        *,
        source: pd.DataFrame | None,
        operation: Callable[[], pd.DataFrame],
    ) -> _DataFrameStageOutput:
        started = perf_counter()
        phase(f"calculating {name}")
        result = operation()
        if not isinstance(result, pd.DataFrame):
            raise TypeError(f"Target stage {name!r} must return a pandas DataFrame.")
        before = tuple(source.columns) if source is not None else ()
        after = tuple(result.columns)
        return _DataFrameStageOutput(
            frame=result,
            report=TargetGenerationStageReport(
                name=name,
                rows=len(result),
                columns_before=len(before),
                columns_after=len(after),
                columns_added=tuple(column for column in after if column not in before),
                duration_seconds=perf_counter() - started,
            ),
        )


@dataclass(frozen=True, slots=True)
class _DataFrameStageOutput:
    frame: pd.DataFrame
    report: TargetGenerationStageReport
