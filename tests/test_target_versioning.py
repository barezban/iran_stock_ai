"""Tests for explicit target-schema and relevance-formula version identities."""

from __future__ import annotations

import pytest

from src.targets.configuration import (
    LEGACY_RELEVANCE_FORMULA_VERSION as CONFIGURATION_LEGACY_FORMULA_VERSION,
)
from src.targets.schema import TARGET_SCHEMA_VERSION as SCHEMA_RUNTIME_VERSION
from src.targets import (
    IMPLEMENTED_RELEVANCE_FORMULA_VERSIONS,
    IMPLEMENTED_TARGET_SCHEMA_VERSIONS,
    LATEST_RELEVANCE_FORMULA_VERSION,
    LATEST_TARGET_SCHEMA_VERSION,
    LEGACY_RELEVANCE_FORMULA_VERSION,
    LEGACY_TARGET_SCHEMA_VERSION,
    RELEVANCE_FORMULA_V2_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    RELEVANCE_FORMULA_VERSION,
    SUPPORTED_RELEVANCE_FORMULA_VERSIONS,
    SUPPORTED_TARGET_SCHEMA_VERSIONS,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TARGET_SCHEMA_VERSION,
    TargetConfig,
    TargetNameSchema,
    validate_target_relevance_versions,
)


def test_explicit_version_constants_distinguish_defined_and_implemented() -> None:
    assert LEGACY_TARGET_SCHEMA_VERSION == "1"
    assert TARGET_SCHEMA_V2_VERSION == TARGET_SCHEMA_VERSION == "2"
    assert TARGET_SCHEMA_V3_VERSION == LATEST_TARGET_SCHEMA_VERSION == "3"
    assert SUPPORTED_TARGET_SCHEMA_VERSIONS == frozenset({"1", "2", "3"})
    assert IMPLEMENTED_TARGET_SCHEMA_VERSIONS == frozenset({"1", "2", "3"})

    assert LEGACY_RELEVANCE_FORMULA_VERSION == "1"
    assert RELEVANCE_FORMULA_V2_VERSION == RELEVANCE_FORMULA_VERSION == "2"
    assert (
        RELEVANCE_FORMULA_V3_VERSION
        == LATEST_RELEVANCE_FORMULA_VERSION
        == "3"
    )
    assert SUPPORTED_RELEVANCE_FORMULA_VERSIONS == frozenset({"1", "2", "3"})
    assert IMPLEMENTED_RELEVANCE_FORMULA_VERSIONS == frozenset({"1", "2", "3"})
    assert CONFIGURATION_LEGACY_FORMULA_VERSION == "1"
    assert SCHEMA_RUNTIME_VERSION == "2"


@pytest.mark.parametrize(
    ("schema_version", "formula_version"),
    [
        ("1", "1"),
        ("1", "2"),
        ("2", "1"),
        ("2", "2"),
        ("3", "3"),
    ],
)
def test_compatible_version_pairs_are_accepted(
    schema_version: str,
    formula_version: str,
) -> None:
    validate_target_relevance_versions(schema_version, formula_version)
    config = TargetConfig(
        schema_version=schema_version,
        relevance_formula_version=formula_version,
    )

    assert config.schema_version == schema_version
    assert config.relevance_formula_version == formula_version


@pytest.mark.parametrize(
    ("schema_version", "formula_version", "message"),
    [
        ("1", "3", "requires target schema version '3'"),
        ("2", "3", "requires target schema version '3'"),
        ("3", "1", "requires relevance formula version '3'"),
        ("3", "2", "requires relevance formula version '3'"),
        ("4", "2", "Unsupported schema_version"),
        ("2", "4", "Unsupported relevance_formula_version"),
    ],
)
def test_incompatible_or_unknown_version_pairs_are_rejected(
    schema_version: str,
    formula_version: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_target_relevance_versions(schema_version, formula_version)
    with pytest.raises(ValueError, match=message):
        TargetConfig(
            schema_version=schema_version,
            relevance_formula_version=formula_version,
        )


def test_v3_configuration_and_runtime_schema_contract_are_valid() -> None:
    config = TargetConfig(
        schema_version=TARGET_SCHEMA_V3_VERSION,
        relevance_formula_version=RELEVANCE_FORMULA_V3_VERSION,
    )

    assert config.relevance_input_scale == pytest.approx(100.0)
    schema = TargetNameSchema(config)
    assert schema.version == TARGET_SCHEMA_V3_VERSION
    assert len(schema.all_target_columns) == 5


def test_existing_defaults_remain_on_implemented_historical_versions() -> None:
    config = TargetConfig()

    assert config.schema_version == LEGACY_TARGET_SCHEMA_VERSION
    assert config.relevance_formula_version == RELEVANCE_FORMULA_V2_VERSION
    assert TargetNameSchema(config).version == LEGACY_TARGET_SCHEMA_VERSION
