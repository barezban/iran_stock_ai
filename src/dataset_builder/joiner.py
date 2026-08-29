"""Compatibility imports for neutral supervised-observation contracts.

The authoritative implementations live in :mod:`src.validation`.
"""

from src.validation.supervised_observations import (
    FeatureJoinInput,
    FeatureSetMapping,
    FeatureTargetJoinReport,
    FeatureTargetJoinResult,
    FeatureTargetJoiner,
    JoinedObservationTable,
    ObservationTableSchema,
)

__all__ = [
    "FeatureJoinInput",
    "FeatureSetMapping",
    "FeatureTargetJoinReport",
    "FeatureTargetJoinResult",
    "FeatureTargetJoiner",
    "JoinedObservationTable",
    "ObservationTableSchema",
]
