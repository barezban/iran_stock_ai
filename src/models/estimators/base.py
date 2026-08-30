"""Task-neutral fitted-estimator contracts used by model adapters."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EstimatorFitReport:
    """DataFrame-free audit of one successful estimator fit."""

    training_rows: int
    validation_rows: int
    feature_count: int
    training_fingerprint: str
    validation_fingerprint: str | None
    best_iteration: int | None

    def __post_init__(self) -> None:
        for name in ("training_rows", "feature_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if (
            not isinstance(self.validation_rows, int)
            or isinstance(self.validation_rows, bool)
            or self.validation_rows < 0
        ):
            raise ValueError("validation_rows must be a non-negative integer.")
        if (
            not isinstance(self.training_fingerprint, str)
            or len(self.training_fingerprint) != 64
        ):
            raise ValueError("training_fingerprint must be a SHA-256 fingerprint.")
        if self.validation_rows == 0:
            if self.validation_fingerprint is not None:
                raise ValueError(
                    "validation_fingerprint must be None without validation rows."
                )
        elif (
            not isinstance(self.validation_fingerprint, str)
            or len(self.validation_fingerprint) != 64
        ):
            raise ValueError(
                "validation_fingerprint must identify supplied validation data."
            )
        if self.best_iteration is not None and (
            not isinstance(self.best_iteration, int)
            or isinstance(self.best_iteration, bool)
            or self.best_iteration < 0
        ):
            raise ValueError("best_iteration must be non-negative or None.")
