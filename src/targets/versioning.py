"""Explicit target-schema and relevance-formula version identities."""

from __future__ import annotations


LEGACY_TARGET_SCHEMA_VERSION = "1"
TARGET_SCHEMA_V2_VERSION = "2"
TARGET_SCHEMA_V3_VERSION = "3"

# Backward-compatible alias retained for callers that historically meant v2.
# New production workflows select TARGET_SCHEMA_V3_VERSION explicitly; changing
# this alias would silently reinterpret existing caller configuration.
TARGET_SCHEMA_VERSION = TARGET_SCHEMA_V2_VERSION
LATEST_TARGET_SCHEMA_VERSION = TARGET_SCHEMA_V3_VERSION

SUPPORTED_TARGET_SCHEMA_VERSIONS = frozenset(
    {
        LEGACY_TARGET_SCHEMA_VERSION,
        TARGET_SCHEMA_V2_VERSION,
        TARGET_SCHEMA_V3_VERSION,
    }
)
IMPLEMENTED_TARGET_SCHEMA_VERSIONS = frozenset(
    {
        LEGACY_TARGET_SCHEMA_VERSION,
        TARGET_SCHEMA_V2_VERSION,
        TARGET_SCHEMA_V3_VERSION,
    }
)


LEGACY_RELEVANCE_FORMULA_VERSION = "1"
RELEVANCE_FORMULA_V2_VERSION = "2"
RELEVANCE_FORMULA_V3_VERSION = "3"

# Backward-compatible alias retained for callers that historically meant v2.
# New schema-v3 workflows select RELEVANCE_FORMULA_V3_VERSION explicitly.
RELEVANCE_FORMULA_VERSION = RELEVANCE_FORMULA_V2_VERSION
LATEST_RELEVANCE_FORMULA_VERSION = RELEVANCE_FORMULA_V3_VERSION

SUPPORTED_RELEVANCE_FORMULA_VERSIONS = frozenset(
    {
        LEGACY_RELEVANCE_FORMULA_VERSION,
        RELEVANCE_FORMULA_V2_VERSION,
        RELEVANCE_FORMULA_V3_VERSION,
    }
)
IMPLEMENTED_RELEVANCE_FORMULA_VERSIONS = frozenset(
    {
        LEGACY_RELEVANCE_FORMULA_VERSION,
        RELEVANCE_FORMULA_V2_VERSION,
        RELEVANCE_FORMULA_V3_VERSION,
    }
)


def validate_target_relevance_versions(
    schema_version: str,
    formula_version: str,
) -> None:
    """Validate known versions and the schema-v3/formula-v3 coupling.

    Historical schema-v1 and schema-v2 configurations retain their accepted
    formula-v1/formula-v2 combinations. The new formula is exclusive to the
    new schema so neither can silently reinterpret an older artifact.
    """
    if schema_version not in SUPPORTED_TARGET_SCHEMA_VERSIONS:
        choices = ", ".join(sorted(SUPPORTED_TARGET_SCHEMA_VERSIONS))
        raise ValueError(
            f"Unsupported schema_version {schema_version!r}; expected one of: "
            f"{choices}."
        )
    if formula_version not in SUPPORTED_RELEVANCE_FORMULA_VERSIONS:
        choices = ", ".join(sorted(SUPPORTED_RELEVANCE_FORMULA_VERSIONS))
        raise ValueError(
            "Unsupported relevance_formula_version "
            f"{formula_version!r}; expected one of: {choices}."
        )
    if schema_version == TARGET_SCHEMA_V3_VERSION:
        if formula_version != RELEVANCE_FORMULA_V3_VERSION:
            raise ValueError(
                "Target schema version '3' requires relevance formula version '3'."
            )
    elif formula_version == RELEVANCE_FORMULA_V3_VERSION:
        raise ValueError(
            "Relevance formula version '3' requires target schema version '3'."
        )


__all__ = [
    "IMPLEMENTED_RELEVANCE_FORMULA_VERSIONS",
    "IMPLEMENTED_TARGET_SCHEMA_VERSIONS",
    "LATEST_RELEVANCE_FORMULA_VERSION",
    "LATEST_TARGET_SCHEMA_VERSION",
    "LEGACY_RELEVANCE_FORMULA_VERSION",
    "LEGACY_TARGET_SCHEMA_VERSION",
    "RELEVANCE_FORMULA_V2_VERSION",
    "RELEVANCE_FORMULA_V3_VERSION",
    "RELEVANCE_FORMULA_VERSION",
    "SUPPORTED_RELEVANCE_FORMULA_VERSIONS",
    "SUPPORTED_TARGET_SCHEMA_VERSIONS",
    "TARGET_SCHEMA_V2_VERSION",
    "TARGET_SCHEMA_V3_VERSION",
    "TARGET_SCHEMA_VERSION",
    "validate_target_relevance_versions",
]
