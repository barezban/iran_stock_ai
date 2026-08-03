"""Domain exceptions raised by preprocessing stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.exceptions import DataValidationError, IranStockAIException


@dataclass(frozen=True, slots=True)
class FinancialViolation:
    """One failed financial invariant with bounded date examples."""

    rule: str
    count: int
    example_dates: tuple[str, ...]


class FinancialDataValidationError(DataValidationError):
    """Raised when a stock violates configured financial invariants."""

    def __init__(
        self,
        *,
        symbol: str | None,
        source: Path | None,
        violations: tuple[FinancialViolation, ...],
    ) -> None:
        self.symbol = symbol
        self.source = source
        self.violations = violations
        identity = f"symbol {symbol!r}" if symbol else "stock frame"
        if source is not None:
            identity += f" from {source}"
        details = "; ".join(
            f"{violation.rule}={violation.count}"
            + (
                f" (examples: {', '.join(violation.example_dates)})"
                if violation.example_dates
                else ""
            )
            for violation in violations
        )
        super().__init__(f"Financial validation failed for {identity}: {details}.")


@dataclass(frozen=True, slots=True)
class MissingValueIssue:
    """One unresolved missing-value condition for a configured column."""

    column: str
    strategy: str
    count: int
    example_dates: tuple[str, ...]


class MissingValueError(DataValidationError):
    """Raised when missing values cannot be handled without violating policy."""

    def __init__(
        self,
        *,
        symbol: str | None,
        source: Path | None,
        issues: tuple[MissingValueIssue, ...],
    ) -> None:
        self.symbol = symbol
        self.source = source
        self.issues = issues
        identity = f"symbol {symbol!r}" if symbol else "stock frame"
        if source is not None:
            identity += f" from {source}"
        details = "; ".join(
            f"{issue.column}[{issue.strategy}]={issue.count}"
            + (
                f" (examples: {', '.join(issue.example_dates)})"
                if issue.example_dates
                else ""
            )
            for issue in issues
        )
        super().__init__(f"Missing-value policy failed for {identity}: {details}.")


class MissingValueConfigurationError(ValueError):
    """Raised when a missing-value strategy is incompatible with its data."""


class CorporateActionError(DataValidationError):
    """Raised when corporate-action adjustment cannot be applied safely."""


class CalendarAlignmentError(DataValidationError):
    """Raised when stock history cannot align to the authoritative calendar."""


class ResamplingError(DataValidationError):
    """Raised when OHLCV bars cannot be resampled without ambiguity."""


class DataQualityError(DataValidationError):
    """Raised when an explicit data-quality enforcement policy fails."""

    def __init__(self, message: str, *, report: object) -> None:
        super().__init__(message)
        self.report = report


class PreprocessingExecutionError(IranStockAIException, RuntimeError):
    """Raised when an unexpected failure crosses a preprocessing boundary."""

    def __init__(
        self,
        *,
        pipeline_name: str,
        operation: str,
        input_identity: str,
        cause: Exception,
    ) -> None:
        self.pipeline_name = pipeline_name
        self.operation = operation
        self.input_identity = input_identity
        self.cause_type = type(cause).__name__
        super().__init__(
            f"{pipeline_name}.{operation} failed unexpectedly for "
            f"{input_identity}: {self.cause_type}: {cause}"
        )
