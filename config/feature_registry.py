"""Validated feature-group configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Mapping


FEATURE_GROUP_NAMES: Final[tuple[str, ...]] = (
    "price_action",
    "consecutive",
    "statistical",
    "expansion_contraction",
    "gap",
    "rolling_position",
    "swing_structure",
    "volume",
    "trend",
    "momentum",
    "moving_average",
    "ichimoku",
    "support_resistance",
    "volatility",
    "risk",
    "market_context",
    "candlestick",
    "time_features",
    "cross_sectional",
    "regime",
)
FEATURE_GROUPS: Final[Mapping[str, bool]] = MappingProxyType(
    dict.fromkeys(FEATURE_GROUP_NAMES, True)
)


def normalize_feature_group(name: str) -> str:
    """Normalize a generator category to its configuration key."""
    return name.strip().lower().replace("-", " ").replace(" ", "_")


@dataclass(frozen=True, slots=True)
class FeatureSettings:
    """Immutable allow-list of feature groups enabled for a pipeline."""

    enabled_groups: frozenset[str] = field(
        default_factory=lambda: frozenset(FEATURE_GROUP_NAMES)
    )

    def __post_init__(self) -> None:
        normalized = frozenset(
            normalize_feature_group(group) for group in self.enabled_groups
        )
        unknown = normalized.difference(FEATURE_GROUP_NAMES)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown feature groups: {names}")
        object.__setattr__(self, "enabled_groups", normalized)

    def is_enabled(self, group: str) -> bool:
        """Return whether a known feature group is enabled."""
        normalized = normalize_feature_group(group)
        if normalized not in FEATURE_GROUP_NAMES:
            raise ValueError(f"Unknown feature group: {normalized}")
        return normalized in self.enabled_groups

    @classmethod
    def from_mapping(cls, groups: Mapping[str, bool]) -> "FeatureSettings":
        """Build settings from an explicit group-to-enabled mapping."""
        normalized = {
            normalize_feature_group(name): enabled for name, enabled in groups.items()
        }
        unknown = set(normalized).difference(FEATURE_GROUP_NAMES)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown feature groups: {names}")
        invalid = [name for name, enabled in normalized.items() if not isinstance(enabled, bool)]
        if invalid:
            raise TypeError("Feature group values must be boolean.")
        enabled_groups = {
            name
            for name in FEATURE_GROUP_NAMES
            if normalized.get(name, True)
        }
        return cls(frozenset(enabled_groups))


DEFAULT_FEATURE_SETTINGS = FeatureSettings()
