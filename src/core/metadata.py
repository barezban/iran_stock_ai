"""Pipeline stage and run execution metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class StageMetadata:
    """Execution metadata for one pipeline stage."""

    stage_name: str
    run_id: str = ""
    stage_index: int = 0
    operation: str = "transform"
    start_time: datetime | None = None
    end_time: datetime | None = None
    duration_seconds: float = 0.0
    success: bool = False
    fitted: bool = False
    cached: bool = False
    cache_identity: str = ""
    cache_namespace: str = ""
    cache_name: str = ""
    cache_version: str = ""
    cache_status: str = "disabled"
    rows_before: int | None = None
    rows_after: int | None = None
    input_type: str = ""
    output_type: str = ""
    error_type: str = ""
    message: str = ""


@dataclass(slots=True)
class PipelineRunMetadata:
    """Summary and stage history for one complete pipeline invocation."""

    run_id: str
    operation: str
    start_time: datetime
    input_type: str
    rows_before: int | None
    end_time: datetime | None = None
    duration_seconds: float = 0.0
    success: bool = False
    output_type: str = ""
    rows_after: int | None = None
    error_type: str = ""
    message: str = ""
    stages: tuple[StageMetadata, ...] = field(default_factory=tuple)

    @property
    def stage_count(self) -> int:
        return len(self.stages)
