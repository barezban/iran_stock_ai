from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class StageMetadata:
    """
    Execution metadata for one pipeline stage.
    """

    stage_name: str

    start_time: Optional[datetime] = None

    end_time: Optional[datetime] = None

    duration_seconds: float = 0.0

    success: bool = False

    cached: bool = False

    rows_before: int = 0

    rows_after: int = 0

    message: str = ""