"""Causal explicit-index and point-in-time equal-weight benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd

from config.constants import DATE_COLUMN, SYMBOL_COLUMN
from config.paths import DEFAULT_PATHS, Paths
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, DataValidationError
from src.core.provenance import configuration_fingerprint
from src.features import FeatureDataReader
from src.preprocessing import ProcessedDataReader

from .configuration import BacktestConfig, BenchmarkConfig, BenchmarkKind
from .contracts import BacktestInputBundle, BacktestKey
from .market_data import IS_LISTED, IS_OBSERVED, BacktestMarketPanel


BENCHMARK_RETURN = "BenchmarkReturn"
BENCHMARK_VALUE = "BenchmarkValue"
CONSTITUENT_COUNT = "ConstituentCount"
OBSERVED_CONSTITUENT_COUNT = "ObservedConstituentCount"
STALE_CONSTITUENT_COUNT = "StaleConstituentCount"
BENCHMARK_COLUMNS = (
    DATE_COLUMN,
    BENCHMARK_RETURN,
    BENCHMARK_VALUE,
    CONSTITUENT_COUNT,
    OBSERVED_CONSTITUENT_COUNT,
    STALE_CONSTITUENT_COUNT,
)


class _ArtifactReader(Protocol):
    def read(self, reference: ArtifactReference) -> object: ...


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Construction diagnostics and complete benchmark lineage."""

    key: BacktestKey
    kind: BenchmarkKind | str
    sessions: int
    start_date: pd.Timestamp | str
    end_date: pd.Timestamp | str
    minimum_constituents: int
    maximum_constituents: int
    stale_sessions: int
    market_fingerprint: str
    configuration_fingerprint: str
    values_fingerprint: str
    explicit_reference: ArtifactReference | None = None
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if self.kind not in ("equal_weight_universe", "explicit_artifact"):
            raise ValueError("kind is unsupported.")
        if (
            not isinstance(self.sessions, int)
            or isinstance(self.sessions, bool)
            or self.sessions <= 0
        ):
            raise ValueError("sessions must be a positive integer.")
        start = _normalized_date(self.start_date, "start_date")
        end = _normalized_date(self.end_date, "end_date")
        if start > end:
            raise ValueError("start_date cannot follow end_date.")
        for name in (
            "minimum_constituents",
            "maximum_constituents",
            "stale_sessions",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.minimum_constituents > self.maximum_constituents:
            raise ValueError("minimum_constituents exceeds maximum_constituents.")
        if self.stale_sessions > self.sessions:
            raise ValueError("stale_sessions exceeds sessions.")
        market = _digest(self.market_fingerprint, "market_fingerprint")
        configuration = _digest(
            self.configuration_fingerprint,
            "configuration_fingerprint",
        )
        values = _digest(self.values_fingerprint, "values_fingerprint")
        reference = self.explicit_reference
        if self.kind == "explicit_artifact":
            if (
                not isinstance(reference, ArtifactReference)
                or reference.stage
                not in (ArtifactStage.PROCESSED, ArtifactStage.FEATURES)
            ):
                raise ArtifactContractError(
                    "An explicit benchmark requires processed or feature lineage."
                )
        elif reference is not None:
            raise ArtifactContractError(
                "Equal-weight benchmarks cannot claim an explicit reference."
            )
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        object.__setattr__(self, "market_fingerprint", market)
        object.__setattr__(self, "configuration_fingerprint", configuration)
        object.__setattr__(self, "values_fingerprint", values)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "kind": self.kind,
                    "dates": (start, end, self.sessions),
                    "constituents": (
                        self.minimum_constituents,
                        self.maximum_constituents,
                    ),
                    "stale_sessions": self.stale_sessions,
                    "market": market,
                    "configuration": configuration,
                    "values": values,
                    "explicit_reference": (
                        None if reference is None else reference.artifact_id
                    ),
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Canonical daily benchmark returns and indexed wealth path."""

    key: BacktestKey
    values: pd.DataFrame
    config: BenchmarkConfig
    report: BenchmarkReport
    data_fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.key, BacktestKey):
            raise TypeError("key must be BacktestKey.")
        if not isinstance(self.config, BenchmarkConfig):
            raise TypeError("config must be BenchmarkConfig.")
        if not isinstance(self.report, BenchmarkReport) or self.report.key != self.key:
            raise ValueError("report differs from the benchmark key.")
        if self.report.kind != self.config.kind:
            raise ArtifactContractError(
                "Benchmark report and configuration kinds differ."
            )
        frame = _validated_values(self.values, self.config)
        if (
            len(frame) != self.report.sessions
            or frame[DATE_COLUMN].iloc[0] != self.report.start_date
            or frame[DATE_COLUMN].iloc[-1] != self.report.end_date
            or fingerprint(frame) != self.report.values_fingerprint
        ):
            raise DataValidationError("Benchmark values differ from the report.")
        counts = frame[CONSTITUENT_COUNT]
        if (
            int(counts.min()) != self.report.minimum_constituents
            or int(counts.max()) != self.report.maximum_constituents
            or int(frame[STALE_CONSTITUENT_COUNT].gt(0).sum())
            != self.report.stale_sessions
        ):
            raise DataValidationError("Benchmark diagnostics differ from values.")
        object.__setattr__(self, "values", frame)
        object.__setattr__(
            self,
            "data_fingerprint",
            fingerprint(
                {
                    "key": self.key.data_fingerprint,
                    "config": configuration_fingerprint(self.config),
                    "report": self.report.data_fingerprint,
                    "values": self.report.values_fingerprint,
                }
            ),
        )


class BenchmarkEngine:
    """Construct the configured benchmark without using future membership."""

    def __init__(
        self,
        config: BacktestConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        processed_reader: _ArtifactReader | None = None,
        feature_reader: _ArtifactReader | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        if not isinstance(self.config, BacktestConfig):
            raise TypeError("config must be BacktestConfig.")
        if not isinstance(paths, Paths):
            raise TypeError("paths must be Paths.")
        self.processed_reader = processed_reader or ProcessedDataReader(paths)
        self.feature_reader = feature_reader or FeatureDataReader(paths)
        for name in ("processed_reader", "feature_reader"):
            if not callable(getattr(getattr(self, name), "read", None)):
                raise TypeError(f"{name} must provide read().")

    def build(
        self,
        market: BacktestMarketPanel,
        benchmark_reference: ArtifactReference | None = None,
    ) -> BenchmarkResult:
        """Build one calendar-aligned benchmark for a backtest market panel."""
        self._validate_market(market)
        benchmark = self.config.benchmark
        if benchmark.kind == "equal_weight_universe":
            if benchmark_reference is not None:
                raise ArtifactContractError(
                    "Equal-weight construction does not accept an explicit reference."
                )
            values = self._equal_weight(market)
            reference = None
        else:
            if benchmark_reference is None:
                raise ArtifactContractError(
                    "Explicit benchmark configuration requires a reference."
                )
            values = self._explicit(market, benchmark_reference)
            reference = benchmark_reference
        return self._result(market, values, reference)

    def build_from_inputs(
        self,
        market: BacktestMarketPanel,
        inputs: BacktestInputBundle,
    ) -> BenchmarkResult:
        """Use the exact benchmark lineage declared by a backtest input bundle."""
        if not isinstance(inputs, BacktestInputBundle):
            raise TypeError("inputs must be BacktestInputBundle.")
        if inputs.key != market.key:
            raise ArtifactContractError("Input and market backtest keys differ.")
        if inputs.configuration_fingerprint != configuration_fingerprint(self.config):
            raise ArtifactContractError(
                "Input and benchmark configurations differ."
            )
        return self.build(market, inputs.benchmark_reference)

    def _equal_weight(self, market: BacktestMarketPanel) -> pd.DataFrame:
        config = self.config.benchmark
        prices: dict[str, float] = {}
        held: tuple[str, ...] = ()
        value = config.base_value
        rows: list[dict[str, object]] = []
        by_date = market.values.groupby(DATE_COLUMN, sort=False)
        for ordinal, (raw_date, session) in enumerate(by_date):
            date = pd.Timestamp(raw_date)
            observed_prices = {
                str(row[SYMBOL_COLUMN]): float(row[config.price_column])
                for _, row in session.loc[session[IS_OBSERVED]].iterrows()
            }
            if ordinal == 0:
                daily_return = 0.0
                observed_count = 0
            else:
                constituent_returns: list[float] = []
                observed_count = 0
                for symbol in held:
                    previous = prices[symbol]
                    current = observed_prices.get(symbol, previous)
                    constituent_returns.append(current / previous - 1.0)
                    observed_count += int(symbol in observed_prices)
                daily_return = float(np.mean(constituent_returns))
                value *= 1.0 + daily_return
            rows.append(
                {
                    DATE_COLUMN: date,
                    BENCHMARK_RETURN: daily_return,
                    BENCHMARK_VALUE: value,
                    CONSTITUENT_COUNT: len(held),
                    OBSERVED_CONSTITUENT_COUNT: observed_count,
                    STALE_CONSTITUENT_COUNT: len(held) - observed_count,
                }
            )
            prices.update(observed_prices)
            listed = session.loc[session[IS_LISTED], SYMBOL_COLUMN].astype(str)
            held = tuple(sorted(symbol for symbol in listed if symbol in prices))
            if len(held) < config.minimum_constituents:
                raise DataValidationError(
                    f"Only {len(held)} benchmark constituents are known at "
                    f"{date.date().isoformat()}; at least "
                    f"{config.minimum_constituents} are required."
                )
        return pd.DataFrame(rows, columns=BENCHMARK_COLUMNS).astype(
            {
                BENCHMARK_RETURN: "float64",
                BENCHMARK_VALUE: "float64",
                CONSTITUENT_COUNT: "int64",
                OBSERVED_CONSTITUENT_COUNT: "int64",
                STALE_CONSTITUENT_COUNT: "int64",
            }
        )

    def _explicit(
        self,
        market: BacktestMarketPanel,
        reference: ArtifactReference,
    ) -> pd.DataFrame:
        if not isinstance(reference, ArtifactReference) or reference.stage not in (
            ArtifactStage.PROCESSED,
            ArtifactStage.FEATURES,
        ):
            raise ArtifactContractError(
                "Explicit benchmark reference must identify processed or feature data."
            )
        reader = (
            self.processed_reader
            if reference.stage is ArtifactStage.PROCESSED
            else self.feature_reader
        )
        loaded = reader.read(reference)
        if getattr(loaded, "reference", None) != reference:
            raise ArtifactContractError(
                "Benchmark reader returned a different artifact generation."
            )
        source = getattr(loaded, "dataframe", None)
        if source is None:
            source = getattr(getattr(loaded, "feature_set", None), "dataframe", None)
        frame = self._validated_explicit_source(source, market)
        prices = frame[self.config.benchmark.price_column].astype("float64")
        returns = prices.pct_change(fill_method=None).fillna(0.0)
        values = self.config.benchmark.base_value * (1.0 + returns).cumprod()
        ones = np.ones(len(frame), dtype=np.int64)
        zeros = np.zeros(len(frame), dtype=np.int64)
        return pd.DataFrame(
            {
                DATE_COLUMN: frame[DATE_COLUMN].to_numpy(),
                BENCHMARK_RETURN: returns.to_numpy(dtype=np.float64),
                BENCHMARK_VALUE: values.to_numpy(dtype=np.float64),
                CONSTITUENT_COUNT: ones,
                OBSERVED_CONSTITUENT_COUNT: ones,
                STALE_CONSTITUENT_COUNT: zeros,
            },
            columns=BENCHMARK_COLUMNS,
        )

    def _validated_explicit_source(
        self,
        value: object,
        market: BacktestMarketPanel,
    ) -> pd.DataFrame:
        if not isinstance(value, pd.DataFrame) or value.empty:
            raise ArtifactContractError(
                "Explicit benchmark artifact contains no valid DataFrame."
            )
        frame = value.copy(deep=True)
        frame.attrs = {}
        price_column = self.config.benchmark.price_column
        if DATE_COLUMN not in frame or price_column not in frame:
            raise DataValidationError(
                f"Explicit benchmark requires Date and {price_column!r}."
            )
        dates = frame[DATE_COLUMN]
        if (
            not pd.api.types.is_datetime64_any_dtype(dates.dtype)
            or dates.isna().any()
            or getattr(dates.dt, "tz", None) is not None
            or not dates.eq(dates.dt.normalize()).all()
            or dates.duplicated().any()
            or not dates.is_monotonic_increasing
        ):
            raise DataValidationError("Explicit benchmark dates are invalid.")
        if not pd.DatetimeIndex(dates).equals(market.calendar.index):
            raise DataValidationError(
                "Explicit benchmark must cover the exact backtest calendar."
            )
        prices = frame[price_column]
        if not pd.api.types.is_numeric_dtype(prices.dtype):
            raise DataValidationError("Explicit benchmark prices must be numeric.")
        numeric = prices.to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all() or (numeric <= 0.0).any():
            raise DataValidationError(
                "Explicit benchmark prices must be finite and positive."
            )
        return frame.loc[:, (DATE_COLUMN, price_column)].reset_index(drop=True)

    def _result(
        self,
        market: BacktestMarketPanel,
        values: pd.DataFrame,
        reference: ArtifactReference | None,
    ) -> BenchmarkResult:
        frame = _validated_values(values, self.config.benchmark)
        counts = frame[CONSTITUENT_COUNT]
        report = BenchmarkReport(
            key=market.key,
            kind=self.config.benchmark.kind,
            sessions=len(frame),
            start_date=frame[DATE_COLUMN].iloc[0],
            end_date=frame[DATE_COLUMN].iloc[-1],
            minimum_constituents=int(counts.min()),
            maximum_constituents=int(counts.max()),
            stale_sessions=int(frame[STALE_CONSTITUENT_COUNT].gt(0).sum()),
            market_fingerprint=market.data_fingerprint,
            configuration_fingerprint=configuration_fingerprint(
                self.config.benchmark
            ),
            values_fingerprint=fingerprint(frame),
            explicit_reference=reference,
        )
        return BenchmarkResult(market.key, frame, self.config.benchmark, report)

    def _validate_market(self, market: BacktestMarketPanel) -> None:
        if not isinstance(market, BacktestMarketPanel):
            raise TypeError("market must be BacktestMarketPanel.")
        if (
            market.key.horizon not in self.config.horizons
            or market.key.partition is not self.config.partition
            or market.key.strategy_name != self.config.strategy_name
        ):
            raise ArtifactContractError(
                "Market key differs from the configured benchmark slice."
            )


def _validated_values(
    value: pd.DataFrame,
    config: BenchmarkConfig,
) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame) or value.empty:
        raise ValueError("Benchmark values must be a non-empty DataFrame.")
    frame = value.copy(deep=True)
    frame.attrs = {}
    if (
        not frame.columns.is_unique
        or tuple(frame.columns) != BENCHMARK_COLUMNS
        or not frame.index.equals(pd.RangeIndex(len(frame)))
    ):
        raise DataValidationError("Benchmark values differ from the canonical schema.")
    dates = frame[DATE_COLUMN]
    if (
        not pd.api.types.is_datetime64_any_dtype(dates.dtype)
        or dates.isna().any()
        or getattr(dates.dt, "tz", None) is not None
        or not dates.eq(dates.dt.normalize()).all()
        or not dates.is_monotonic_increasing
        or dates.duplicated().any()
    ):
        raise DataValidationError("Benchmark dates are invalid.")
    for name in (BENCHMARK_RETURN, BENCHMARK_VALUE):
        if not pd.api.types.is_float_dtype(frame[name].dtype):
            raise DataValidationError(f"{name} must use floating dtype.")
        if not np.isfinite(frame[name].to_numpy(dtype=np.float64)).all():
            raise DataValidationError(f"{name} must be finite.")
    if frame[BENCHMARK_RETURN].le(-1.0).any():
        raise DataValidationError("Benchmark returns must be greater than -100%.")
    if frame[BENCHMARK_VALUE].le(0.0).any():
        raise DataValidationError("Benchmark values must be positive.")
    if not math.isclose(
        float(frame[BENCHMARK_VALUE].iloc[0]),
        config.base_value,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ) or float(frame[BENCHMARK_RETURN].iloc[0]) != 0.0:
        raise DataValidationError("Benchmark path must start at base_value with zero return.")
    expected_values = config.base_value * (
        1.0 + frame[BENCHMARK_RETURN]
    ).cumprod()
    if not np.allclose(
        frame[BENCHMARK_VALUE],
        expected_values,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise DataValidationError("Benchmark value path does not compound returns.")
    for name in (
        CONSTITUENT_COUNT,
        OBSERVED_CONSTITUENT_COUNT,
        STALE_CONSTITUENT_COUNT,
    ):
        if (
            not pd.api.types.is_integer_dtype(frame[name].dtype)
            or frame[name].isna().any()
            or frame[name].lt(0).any()
        ):
            raise DataValidationError(f"{name} must be non-negative integer.")
    if not (
        frame[OBSERVED_CONSTITUENT_COUNT]
        + frame[STALE_CONSTITUENT_COUNT]
    ).equals(frame[CONSTITUENT_COUNT]):
        raise DataValidationError("Benchmark constituent counts do not reconcile.")
    return frame


def _normalized_date(value: pd.Timestamp | str, name: str) -> pd.Timestamp:
    try:
        date = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid date.") from error
    if pd.isna(date) or date.tz is not None or date != date.normalize():
        raise ValueError(f"{name} must be a normalized timezone-naive date.")
    return date


def _digest(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 fingerprint.")
    return value


__all__ = [
    "BENCHMARK_COLUMNS",
    "BENCHMARK_RETURN",
    "BENCHMARK_VALUE",
    "CONSTITUENT_COUNT",
    "OBSERVED_CONSTITUENT_COUNT",
    "STALE_CONSTITUENT_COUNT",
    "BenchmarkEngine",
    "BenchmarkReport",
    "BenchmarkResult",
]
