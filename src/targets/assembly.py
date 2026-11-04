"""Validated whole-universe assembly and cross-sectional relevance grading."""

from __future__ import annotations
from .progress import phase
from src.utils.progress import ProgressStatus

import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from src.core.cache import fingerprint
from src.core.exceptions import DataValidationError, TargetGenerationError

from .configuration import TargetConfig
from .schema import TargetNameSchema
from .universe import UniverseTargetResult
from .validation import TargetSet, TargetSetValidator, TargetValidationReport


TARGET_RELEVANCE_GRADE = "Target_RelevanceGrade"
TargetSetMapping: TypeAlias = Mapping[str, TargetSet]
UniverseAssemblyInput: TypeAlias = TargetSetMapping | UniverseTargetResult


def _grade_dtype(grade_count: int) -> str:
    maximum = grade_count - 1
    if maximum <= np.iinfo(np.int8).max:
        return "Int8"
    if maximum <= np.iinfo(np.int16).max:
        return "Int16"
    if maximum <= np.iinfo(np.int32).max:
        return "Int32"
    return "Int64"


def _calculate_relevance_grades(
    frame: pd.DataFrame,
    config: TargetConfig,
    schema: TargetNameSchema,
) -> tuple[pd.Series, int, int]:
    relevance = schema.for_horizon(config.horizons[0]).relevance_score
    available = frame[schema.label_available]
    grades = pd.Series(
        pd.NA,
        index=frame.index,
        dtype=_grade_dtype(config.relevance_grade_count),
        name=TARGET_RELEVANCE_GRADE,
    )
    midpoint = (config.relevance_grade_count - 1) // 2
    singleton_groups = 0
    constant_groups = 0
    grouped = frame.loc[available].groupby(
        [schema.date, schema.horizon],
        sort=False,
        observed=True,
    )
    total_groups = grouped.ngroups
    phase("grading daily relevance groups", task="grading", total=total_groups, unit="date/horizon groups")
    for number, (key, group) in enumerate(grouped, 1):
        values = group[relevance]
        assigned: np.ndarray
        if len(group) == 1:
            singleton_groups += 1
            assigned = np.full(1, midpoint, dtype=np.int64)
        elif values.nunique(dropna=False) == 1:
            constant_groups += 1
            assigned = np.full(len(group), midpoint, dtype=np.int64)
        else:
            percentiles = (values.rank(method="average") - 1.0) / (
                len(group) - 1.0
            )
            assigned = np.rint(
                percentiles.to_numpy() * (config.relevance_grade_count - 1)
            ).astype(np.int64)
        grades.loc[group.index] = assigned
        if number % 100 == 0 or number == total_groups:
            phase("grading daily relevance groups", task="grading", horizon=int(key[1]),
                  completed=number, total=total_groups, unit="date/horizon groups", status=ProgressStatus.RUNNING)
    phase("daily relevance grades computed", task="grading", completed=total_groups,
          total=total_groups, unit="date/horizon groups", status=ProgressStatus.COMPLETED)
    return grades, singleton_groups, constant_groups


@dataclass(frozen=True, slots=True)
class UniverseAssemblyConfig:
    """Policies for assembling complete per-symbol target artifacts."""

    allow_partial_universe: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.allow_partial_universe, bool):
            raise TypeError("allow_partial_universe must be boolean.")


@dataclass(frozen=True, slots=True)
class UniverseAssemblyReport:
    """Audit summary for one assembled and graded universe."""

    symbols: tuple[str, ...]
    horizons: tuple[int, ...]
    rows: int
    available_rows: int
    unavailable_rows: int
    ranking_groups: int
    singleton_groups: int
    constant_relevance_groups: int
    grade_count: int
    data_fingerprint: str


@dataclass(frozen=True, slots=True)
class UniverseTargetSet:
    """Validated market-wide targets including Stage-B integer relevance grades."""

    dataframe: pd.DataFrame
    config: TargetConfig = TargetConfig()
    validation: TargetValidationReport = field(init=False)
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, TargetConfig):
            raise TypeError("config must be a TargetConfig instance.")
        if not isinstance(self.dataframe, pd.DataFrame):
            raise TypeError("dataframe must be a pandas DataFrame.")
        owned = self.dataframe.copy(deep=True)
        schema = TargetNameSchema(self.config)
        expected = (*schema.dataset_columns, TARGET_RELEVANCE_GRADE)
        if tuple(owned.columns) != expected:
            raise DataValidationError(
                "Universe target columns must follow the canonical schema and end "
                f"with {TARGET_RELEVANCE_GRADE!r}."
            )
        base = owned.loc[:, schema.dataset_columns]
        validation = TargetSetValidator(self.config).validate(base, stage="complete")
        grades = owned[TARGET_RELEVANCE_GRADE]
        expected_dtype = _grade_dtype(self.config.relevance_grade_count)
        if str(grades.dtype) != expected_dtype:
            raise DataValidationError(
                f"Relevance grades must use nullable {expected_dtype} dtype."
            )
        available = owned[schema.label_available].to_numpy(dtype=bool, copy=False)
        if grades[available].isna().any():
            raise DataValidationError("Available rows require relevance grades.")
        if grades[~available].notna().any():
            raise DataValidationError("Unavailable rows must have missing grades.")
        known = grades.dropna()
        if not is_integer_dtype(known.dtype) or (
            (known < 0).any()
            or (known >= self.config.relevance_grade_count).any()
        ):
            raise DataValidationError(
                "Relevance grades must be integers in the configured range."
            )
        expected_grades, _, _ = _calculate_relevance_grades(
            owned,
            self.config,
            schema,
        )
        if not grades.equals(expected_grades):
            raise DataValidationError(
                "Relevance grades are inconsistent with cross-sectional "
                "Date/Horizon relevance ranks."
            )
        keys = [schema.date, schema.horizon, schema.symbol]
        expected_order = owned.sort_values(keys, kind="stable").index
        if not owned.index.equals(expected_order):
            raise DataValidationError(
                "Universe targets must be sorted by Date, Horizon, and Symbol."
            )
        object.__setattr__(self, "dataframe", owned)
        object.__setattr__(self, "validation", validation)
        object.__setattr__(self, "data_fingerprint", fingerprint(owned))

    @property
    def symbols(self) -> tuple[str, ...]:
        return self.validation.symbols

    @property
    def horizons(self) -> tuple[int, ...]:
        return self.validation.horizons

    @property
    def available_rows(self) -> int:
        return self.validation.available_rows

    @property
    def unavailable_rows(self) -> int:
        return self.validation.unavailable_rows

    def available_frame(self) -> pd.DataFrame:
        """Return a training-safe copy containing only complete target rows."""
        name = TargetNameSchema(self.config).label_available
        return self.dataframe.loc[self.dataframe[name]].copy(deep=True)

    def __len__(self) -> int:
        return len(self.dataframe)


@dataclass(frozen=True, slots=True)
class UniverseAssemblyResult:
    """Assembled universe target set and its audit report."""

    target_set: UniverseTargetSet
    report: UniverseAssemblyReport


class UniverseTargetAssembler:
    """Combine per-symbol targets and grade relevance per Date/Horizon group.

    Grades range from zero (least relevant) to ``grade_count - 1`` (most
    relevant). Average cross-sectional ranks make tied scores receive identical
    grades and remove dependence on input row order. A constant or singleton
    cross-section receives the neutral midpoint grade.
    """

    def __init__(
        self,
        target_config: TargetConfig | None = None,
        *,
        config: UniverseAssemblyConfig | None = None,
    ) -> None:
        self.target_config = target_config or TargetConfig()
        if not isinstance(self.target_config, TargetConfig):
            raise TypeError("target_config must be TargetConfig.")
        self.config = config or UniverseAssemblyConfig()
        if not isinstance(self.config, UniverseAssemblyConfig):
            raise TypeError("config must be UniverseAssemblyConfig.")
        self.schema = TargetNameSchema(self.target_config)
        self.last_report: UniverseAssemblyReport | None = None

    def assemble(self, value: UniverseAssemblyInput) -> UniverseTargetSet:
        """Return one validated, sorted, and graded universe target table."""
        return self.assemble_with_report(value).target_set

    def transform(self, value: UniverseAssemblyInput) -> UniverseTargetSet:
        """Pipeline-compatible alias for :meth:`assemble`."""
        return self.assemble(value)

    def assemble_with_report(
        self,
        value: UniverseAssemblyInput,
    ) -> UniverseAssemblyResult:
        """Assemble targets and return the target set plus group diagnostics."""
        target_sets = self._resolve_input(value)
        normalized_symbols: set[str] = set()
        for raw_symbol in target_sets:
            if not isinstance(raw_symbol, str):
                raise DataValidationError("Assembly symbols must be strings.")
            normalized = unicodedata.normalize("NFC", raw_symbol).strip().casefold()
            if normalized in normalized_symbols:
                raise DataValidationError(
                    f"Duplicate normalized assembly symbol: {raw_symbol!r}."
                )
            normalized_symbols.add(normalized)
        frames = [
            self._validated_symbol_frame(symbol, target_set)
            for symbol, target_set in target_sets.items()
        ]
        assembled = pd.concat(frames, axis=0, ignore_index=True, copy=False)
        assembled = assembled.sort_values(
            [self.schema.date, self.schema.horizon, self.schema.symbol],
            kind="stable",
            ignore_index=True,
        )
        grades, singleton_groups, constant_groups = self._relevance_grades(assembled)
        assembled[TARGET_RELEVANCE_GRADE] = grades
        target_set = UniverseTargetSet(assembled, self.target_config)
        available = assembled.loc[assembled[self.schema.label_available]]
        ranking_groups = available.groupby(
            [self.schema.date, self.schema.horizon],
            sort=False,
            observed=True,
        ).ngroups
        report = UniverseAssemblyReport(
            symbols=target_set.symbols,
            horizons=target_set.horizons,
            rows=len(target_set),
            available_rows=target_set.available_rows,
            unavailable_rows=target_set.unavailable_rows,
            ranking_groups=ranking_groups,
            singleton_groups=singleton_groups,
            constant_relevance_groups=constant_groups,
            grade_count=self.target_config.relevance_grade_count,
            data_fingerprint=target_set.data_fingerprint,
        )
        self.last_report = report
        return UniverseAssemblyResult(target_set, report)

    def _resolve_input(self, value: UniverseAssemblyInput) -> TargetSetMapping:
        if isinstance(value, UniverseTargetResult):
            if value.report.failures and not self.config.allow_partial_universe:
                raise TargetGenerationError(
                    "Cannot assemble a partial universe while failures are present."
                )
            target_sets: TargetSetMapping = value.target_sets
        elif isinstance(value, Mapping):
            target_sets = value
        else:
            raise TypeError(
                "value must be a symbol-to-TargetSet mapping or UniverseTargetResult."
            )
        if not target_sets:
            raise DataValidationError("At least one TargetSet is required for assembly.")
        return target_sets

    def _validated_symbol_frame(
        self,
        raw_symbol: str,
        target_set: TargetSet,
    ) -> pd.DataFrame:
        if not isinstance(raw_symbol, str) or not raw_symbol.strip():
            raise DataValidationError("Assembly symbols must be non-blank strings.")
        symbol = unicodedata.normalize("NFC", raw_symbol).strip()
        if symbol != raw_symbol:
            raise DataValidationError(
                "Assembly mapping symbols must already be stripped NFC strings."
            )
        if not isinstance(target_set, TargetSet):
            raise TypeError(f"Assembly value for {symbol!r} must be TargetSet.")
        if target_set.config != self.target_config:
            raise DataValidationError(
                f"Target configuration for {symbol!r} does not match the assembler."
            )
        revalidated = TargetSet(target_set.dataframe, self.target_config)
        if revalidated.symbols != (symbol,):
            raise DataValidationError(
                f"Assembly key {symbol!r} does not match TargetSet symbol."
            )
        return revalidated.dataframe

    def _relevance_grades(
        self,
        frame: pd.DataFrame,
    ) -> tuple[pd.Series, int, int]:
        return _calculate_relevance_grades(
            frame,
            self.target_config,
            self.schema,
        )
