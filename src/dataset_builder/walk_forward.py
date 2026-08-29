"""Compatibility imports for neutral expanding-window planning.

The authoritative implementations live in :mod:`src.validation`.
"""

from src.validation.expanding_window import (
    ExpandingWindowSplitReport,
    ExpandingWindowSplitResult,
    ExpandingWindowSplitter,
    HorizonSplitSummary,
)

__all__ = [
    "ExpandingWindowSplitReport",
    "ExpandingWindowSplitResult",
    "ExpandingWindowSplitter",
    "HorizonSplitSummary",
]
