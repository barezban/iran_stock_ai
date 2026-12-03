"""Tests for validated content-addressed per-symbol target persistence."""

from __future__ import annotations

import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from config.paths import Paths
from src.core.cache import fingerprint
from src.core.exceptions import CacheCorruptionError, DataValidationError
from src.targets import (
    TARGET_ARTIFACT_VERSION,
    TargetCacheArtifact,
    TargetConfig,
    TargetGenerator,
    TargetPersistence,
    TargetPersistenceConfig,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0],
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name="Date"),
    )


def _persistence(tmp_path, **overrides) -> TargetPersistence:
    return TargetPersistence(
        Paths(project_root=tmp_path),
        config=TargetPersistenceConfig(**overrides),
    )


def test_target_cache_artifact_version_is_v4() -> None:
    assert TARGET_ARTIFACT_VERSION == "4"
    assert TargetPersistenceConfig().artifact_version == "4"


def test_first_generation_misses_then_second_generation_hits(tmp_path) -> None:
    config = TargetConfig(horizons=(2, 3))
    persistence = _persistence(tmp_path)
    generator = TargetGenerator(config, persistence=persistence)

    first = generator.generate_with_report(_frame(), symbol="TEST")
    second = generator.generate_with_report(_frame(), symbol="TEST")

    assert first.report.cache_status == "miss"
    assert first.report.cache_identity
    assert first.report.stages[-1].name == "cache_save"
    assert second.report.cache_status == "hit"
    assert second.report.cache_identity == first.report.cache_identity
    assert [stage.name for stage in second.report.stages] == ["cache_load"]
    pdt.assert_frame_equal(
        first.target_set.dataframe,
        second.target_set.dataframe,
    )
    assert first.target_set.data_fingerprint == second.target_set.data_fingerprint


def test_artifact_is_persisted_under_configured_target_directory(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)
    persistence = TargetPersistence(paths)
    config = TargetConfig(horizons=(3,))

    result = TargetGenerator(config, persistence=persistence).generate_with_report(
        _frame(),
        symbol="TEST",
    )
    identity = persistence.identity(
        _frame(),
        symbol="TEST",
        target_config=config,
    )

    assert result.report.cache_identity == identity.digest
    assert persistence.cache_manager.exists(identity)
    assert persistence.cache_manager.cache_dir == paths.target_data_dir / "symbols"
    assert list((paths.target_data_dir / "symbols").rglob("*.joblib"))
    assert list((paths.target_data_dir / "symbols").rglob("*.json"))


def test_v3_cache_envelope_persists_schema_and_formula_lineage(tmp_path) -> None:
    config = TargetConfig(
        horizons=(3,),
        schema_version="3",
        relevance_formula_version="3",
    )
    persistence = _persistence(tmp_path)
    source = _frame()
    TargetGenerator(config, persistence=persistence).generate(source, symbol="TEST")
    identity = persistence.identity(source, symbol="TEST", target_config=config)

    artifact = persistence.cache_manager.load(identity)

    assert isinstance(artifact, TargetCacheArtifact)
    assert artifact.schema_version == "3"
    assert artifact.relevance_formula_version == "3"


def test_cached_artifact_is_semantically_revalidated_on_load(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    source = _frame()
    generated = TargetGenerator(config, persistence=persistence).generate(
        source,
        symbol="TEST",
    )
    identity = persistence.identity(
        source,
        symbol="TEST",
        target_config=config,
    )

    loaded = persistence.load(
        identity,
        symbol="TEST",
        target_config=config,
    )

    pdt.assert_frame_equal(loaded.dataframe, generated.dataframe)
    assert loaded.data_fingerprint == generated.data_fingerprint


def test_source_value_change_produces_a_new_cache_identity(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    generator = TargetGenerator(config, persistence=persistence)
    source = _frame()
    first = generator.generate_with_report(source, symbol="TEST")
    changed = source.copy()
    changed.loc[pd.Timestamp("2024-01-04"), [OPEN, HIGH, LOW, CLOSE]] *= 1.01

    second = generator.generate_with_report(changed, symbol="TEST")

    assert second.report.cache_status == "miss"
    assert second.report.cache_identity != first.report.cache_identity


def test_unrelated_columns_do_not_invalidate_target_identity(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    generator = TargetGenerator(config, persistence=persistence)
    source = _frame()
    first = generator.generate_with_report(source, symbol="TEST")
    with_unrelated = source.assign(UnrelatedFeature=range(len(source)))

    second = generator.generate_with_report(with_unrelated, symbol="TEST")

    assert second.report.cache_status == "hit"
    assert second.report.cache_identity == first.report.cache_identity


def test_cache_hit_cannot_bypass_current_source_validation(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    generator = TargetGenerator(config, persistence=persistence)
    source = _frame().reset_index()
    generator.generate(source, symbol="TEST")
    invalid = source.copy()
    invalid.index = [0] * len(invalid)

    with pytest.raises(DataValidationError, match="index must be unique"):
        generator.generate(invalid, symbol="TEST")

    assert generator.last_report is not None
    assert generator.last_report.failed_stage == "cache_load"


def test_configuration_change_produces_a_new_cache_identity(tmp_path) -> None:
    persistence = _persistence(tmp_path)
    first_config = TargetConfig(horizons=(3,))
    second_config = TargetConfig(horizons=(3,), return_threshold=0.075)

    first = TargetGenerator(
        first_config,
        persistence=persistence,
    ).generate_with_report(_frame(), symbol="TEST")
    second = TargetGenerator(
        second_config,
        persistence=persistence,
    ).generate_with_report(_frame(), symbol="TEST")

    assert first.report.cache_identity != second.report.cache_identity
    assert second.report.cache_status == "miss"


def test_schema_v1_and_v2_use_distinct_cache_identities(tmp_path) -> None:
    persistence = _persistence(tmp_path)
    source = _frame()
    v1 = TargetConfig(horizons=(3,))
    v2 = TargetConfig(horizons=(3,), schema_version="2")

    v1_identity = persistence.identity(source, symbol="TEST", target_config=v1)
    v2_identity = persistence.identity(source, symbol="TEST", target_config=v2)
    first = TargetGenerator(v2, persistence=persistence).generate_with_report(
        source,
        symbol="TEST",
    )
    second = TargetGenerator(v2, persistence=persistence).generate_with_report(
        source,
        symbol="TEST",
    )

    assert v1_identity.version == v2_identity.version == TARGET_ARTIFACT_VERSION
    assert v1_identity.digest != v2_identity.digest
    assert first.report.cache_status == "miss"
    assert second.report.cache_status == "hit"
    assert second.target_set.validation.schema_version == "2"


def test_relevance_formula_versions_use_distinct_cache_identities(tmp_path) -> None:
    persistence = _persistence(tmp_path)
    source = _frame()
    legacy = TargetConfig(horizons=(3,), relevance_formula_version="1")
    percentage_points = TargetConfig(horizons=(3,))

    legacy_identity = persistence.identity(
        source, symbol="TEST", target_config=legacy
    )
    percentage_point_identity = persistence.identity(
        source, symbol="TEST", target_config=percentage_points
    )

    assert legacy_identity.version == percentage_point_identity.version == "4"
    assert legacy_identity.digest != percentage_point_identity.digest


def test_v2_persistence_rejects_legacy_cache_identity_version(tmp_path) -> None:
    source = _frame()
    target_config = TargetConfig(horizons=(3,))
    legacy = _persistence(tmp_path, artifact_version="1")
    TargetGenerator(target_config, persistence=legacy).generate(
        source,
        symbol="TEST",
    )
    legacy_identity = legacy.identity(
        source,
        symbol="TEST",
        target_config=target_config,
    )
    current = _persistence(tmp_path)

    with pytest.raises(CacheCorruptionError, match="artifact version"):
        current.load(
            legacy_identity,
            symbol="TEST",
            target_config=target_config,
        )


def test_checksum_valid_but_wrong_payload_is_regenerated(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    source = _frame()
    generator = TargetGenerator(config, persistence=persistence)
    first = generator.generate_with_report(source, symbol="TEST")
    identity = persistence.identity(
        source,
        symbol="TEST",
        target_config=config,
    )
    persistence.cache_manager.save(identity, {"not": "a target artifact"})

    regenerated = generator.generate_with_report(source, symbol="TEST")

    assert first.report.cache_status == "miss"
    assert regenerated.report.cache_status == "regenerated"
    assert regenerated.report.stages[-1].name == "cache_save"
    assert persistence.cache_manager.exists(identity)


def test_checksum_valid_but_semantically_invalid_targets_are_regenerated(
    tmp_path,
) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    source = _frame()
    valid = TargetGenerator(config).generate(source, symbol="TEST")
    identity = persistence.identity(
        source,
        symbol="TEST",
        target_config=config,
    )
    invalid_frame = valid.dataframe.copy()
    invalid_frame.loc[0, "Target_Relevance"] = -1.0
    persistence.cache_manager.save(
        identity,
        TargetCacheArtifact(
            dataframe=invalid_frame,
            symbol="TEST",
            target_config=config,
            schema_version=config.schema_version,
            cache_identity_digest=identity.digest,
            target_fingerprint=fingerprint(invalid_frame),
        ),
    )

    result = TargetGenerator(
        config,
        persistence=persistence,
    ).generate_with_report(source, symbol="TEST")

    assert result.report.cache_status == "regenerated"
    assert (result.target_set.dataframe["Target_Relevance"].dropna() >= 0.0).all()


def test_refresh_policy_forces_regeneration(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    normal = _persistence(tmp_path)
    TargetGenerator(config, persistence=normal).generate(_frame(), symbol="TEST")
    refresh = _persistence(tmp_path, refresh_cache=True)

    result = TargetGenerator(
        config,
        persistence=refresh,
    ).generate_with_report(_frame(), symbol="TEST")

    assert result.report.cache_status == "regenerated"
    assert result.report.stages[-1].name == "cache_save"


def test_disabled_persistence_preserves_uncached_behavior(tmp_path) -> None:
    persistence = _persistence(tmp_path, enabled=False)
    result = TargetGenerator(
        TargetConfig(horizons=(3,)),
        persistence=persistence,
    ).generate_with_report(_frame(), symbol="TEST")

    assert result.report.cache_status == "disabled"
    assert result.report.cache_identity == ""
    assert [stage.name for stage in result.report.stages] == [
        "forward_path",
        "binary_outcomes",
        "relevance_score",
        "target_set_validation",
    ]
    assert not list(persistence.cache_manager.cache_dir.rglob("*.joblib"))


def test_persistence_revalidates_mutated_target_set_before_save(tmp_path) -> None:
    config = TargetConfig(horizons=(3,))
    persistence = _persistence(tmp_path)
    source = _frame()
    target_set = TargetGenerator(config).generate(source, symbol="TEST")
    identity = persistence.identity(
        source,
        symbol="TEST",
        target_config=config,
    )
    target_set.dataframe.loc[0, "Target_Relevance"] = -1.0

    with pytest.raises(DataValidationError):
        persistence.save(identity, target_set)


def test_identity_contract_rejects_wrong_configuration(tmp_path) -> None:
    persistence = _persistence(tmp_path)
    source = _frame()
    config = TargetConfig(horizons=(3,))
    other = TargetConfig(horizons=(3,), return_threshold=0.075)
    identity = persistence.identity(
        source,
        symbol="TEST",
        target_config=config,
    )

    with pytest.raises(CacheCorruptionError, match="configuration identity"):
        persistence.load(identity, symbol="TEST", target_config=other)


@pytest.mark.parametrize(
    ("overrides", "exception", "message"),
    [
        ({"enabled": 1}, TypeError, "enabled"),
        ({"refresh_cache": 0}, TypeError, "refresh_cache"),
        ({"namespace": " "}, ValueError, "namespace"),
        ({"artifact_version": ""}, ValueError, "artifact_version"),
    ],
)
def test_invalid_persistence_configuration_is_rejected(
    overrides: dict[str, object],
    exception: type[Exception],
    message: str,
) -> None:
    with pytest.raises(exception, match=message):
        TargetPersistenceConfig(**overrides)
