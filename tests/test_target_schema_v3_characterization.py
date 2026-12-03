"""Freeze v1/v2 behavior while target-schema-v3 is implemented incrementally.

These tests characterize the historical contracts that schema v3 must not
silently reinterpret. The v1 and v2 behavior assertions remain permanent
compatibility coverage as the v3 lifecycle is introduced step by step.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN
from config.paths import Paths
from src.inference import DailyInferenceConfig
from src.models import ModelFamily
from src.portfolio import PortfolioConfig
from src.targets import (
    LEGACY_RELEVANCE_FORMULA_VERSION,
    LEGACY_TARGET_SCHEMA_VERSION,
    RELEVANCE_FORMULA_V2_VERSION,
    RELEVANCE_FORMULA_V3_VERSION,
    RELEVANCE_FORMULA_VERSION,
    SUPPORTED_RELEVANCE_FORMULA_VERSIONS,
    SUPPORTED_TARGET_SCHEMA_VERSIONS,
    TARGET_ARTIFACT_VERSION,
    TARGET_RELEVANCE_GRADE,
    TARGET_SCHEMA_V2_VERSION,
    TARGET_SCHEMA_V3_VERSION,
    TARGET_SCHEMA_VERSION,
    BinaryOutcomeGenerator,
    PartitionedTargetDatasetWriter,
    RelevanceScoreGenerator,
    TargetConfig,
    TargetDatasetManifest,
    TargetGenerator,
    ForwardPathCalculator,
    TargetNameSchema,
    TargetPersistence,
    UniverseTargetAssembler,
)


V1_TARGETS = (
    "Target_MaxReturn",
    "Target_MaxDrawdown",
    "Target_TimeToPeak",
    "Target_ReturnAtLeast10Pct",
    "Target_DrawdownAtMost5Pct",
    "Target_Relevance",
)
V2_TARGETS = (
    "Target_MaxReturn",
    "Target_PrePeakDrawdown",
    "Target_MaxAdverseExcursion",
    "Target_TimeToPeak",
    "Target_ReturnAtLeast10Pct",
    "Target_MaxAdverseExcursionAtMost5Pct",
    "Target_Relevance",
)
V3_TARGETS = (
    "Target_MaxReturn",
    "Target_MaxAdverseExcursion",
    "Target_ReturnAtLeast10Pct",
    "Target_MaxAdverseExcursionAtMost5Pct",
    "Target_Relevance",
)


def _prices(*, return_boost: float = 0.0) -> pd.DataFrame:
    """Return one decision row followed by a hand-checkable three-day path."""
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 102.0, 103.0],
            HIGH: [95.0, 102.0, 110.0 + return_boost, 106.0, 105.0],
            LOW: [85.0, 98.0, 95.0, 70.0, 99.0],
            CLOSE: [92.0, 101.0, 105.0, 90.0, 102.0],
        },
        index=pd.date_range("2024-01-01", periods=5, freq="D", name="Date"),
    )


def _generated(schema_version: str, *, formula_version: str = "2") -> pd.DataFrame:
    config = TargetConfig(
        horizons=(3,),
        schema_version=schema_version,
        relevance_formula_version=formula_version,
    )
    return TargetGenerator(config).generate(_prices(), symbol="TEST").dataframe


def _universe(*, schema_version: str, formula_version: str = "2"):
    config = TargetConfig(
        horizons=(3,),
        schema_version=schema_version,
        relevance_formula_version=formula_version,
        relevance_grade_count=8,
    )
    targets = {
        "A": TargetGenerator(config).generate(_prices(), symbol="A"),
        "B": TargetGenerator(config).generate(
            _prices(return_boost=10.0), symbol="B"
        ),
    }
    return UniverseTargetAssembler(config).assemble(targets)


def test_v3_version_and_runtime_schema_boundary_is_explicit() -> None:
    """Record the v3 version and its five-target runtime column contract."""
    assert LEGACY_TARGET_SCHEMA_VERSION == "1"
    assert TARGET_SCHEMA_VERSION == TARGET_SCHEMA_V2_VERSION == "2"
    assert TARGET_SCHEMA_V3_VERSION == "3"
    assert SUPPORTED_TARGET_SCHEMA_VERSIONS == frozenset({"1", "2", "3"})
    assert LEGACY_RELEVANCE_FORMULA_VERSION == "1"
    assert RELEVANCE_FORMULA_VERSION == RELEVANCE_FORMULA_V2_VERSION == "2"
    assert RELEVANCE_FORMULA_V3_VERSION == "3"
    assert SUPPORTED_RELEVANCE_FORMULA_VERSIONS == frozenset({"1", "2", "3"})

    v3 = TargetConfig(
        schema_version="3",
        relevance_formula_version="3",
    )
    schema = TargetNameSchema(v3)
    columns = schema.for_horizon(5)
    assert schema.all_target_columns == V3_TARGETS
    assert columns.quantile_regression == V3_TARGETS[:2]
    assert columns.classification == V3_TARGETS[2:4]
    assert columns.ranking == V3_TARGETS[4:]


def test_v3_forward_path_calculates_only_return_and_mae() -> None:
    config = TargetConfig(
        horizons=(3,),
        schema_version="3",
        relevance_formula_version="3",
    )

    result = ForwardPathCalculator(config).calculate(_prices(), symbol="TEST")
    assert result.columns.tolist() == [
        "Date",
        "Symbol",
        "Horizon",
        "EntryDate",
        "EntryPrice",
        "LabelEndDate",
        "LabelAvailable",
        "Target_MaxReturn",
        "Target_MaxAdverseExcursion",
    ]
    first = result.iloc[0]
    assert first["Target_MaxReturn"] == pytest.approx(0.10)
    assert first["Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert "Target_PrePeakDrawdown" not in result
    assert "Target_TimeToPeak" not in result

    binary = BinaryOutcomeGenerator(config).generate(result)
    assert binary["Target_ReturnAtLeast10Pct"].iloc[0] == 1
    assert binary["Target_MaxAdverseExcursionAtMost5Pct"].iloc[0] == 0
    assert str(binary["Target_ReturnAtLeast10Pct"].dtype) == "Int8"
    assert str(binary["Target_MaxAdverseExcursionAtMost5Pct"].dtype) == "Int8"
    assert binary.loc[
        ~binary["LabelAvailable"],
        [
            "Target_ReturnAtLeast10Pct",
            "Target_MaxAdverseExcursionAtMost5Pct",
        ],
    ].isna().all().all()

    complete = TargetGenerator(config).generate(_prices(), symbol="TEST")
    assert complete.dataframe["Target_Relevance"].iloc[0] == pytest.approx(
        10.0**1.5 / (1.0 + 0.2 * 30.0)
    )


@pytest.mark.parametrize(
    ("version", "targets", "quantiles", "classifiers"),
    [
        (
            "1",
            V1_TARGETS,
            (
                "Target_MaxReturn",
                "Target_MaxDrawdown",
                "Target_TimeToPeak",
            ),
            (
                "Target_ReturnAtLeast10Pct",
                "Target_DrawdownAtMost5Pct",
            ),
        ),
        (
            "2",
            V2_TARGETS,
            (
                "Target_MaxReturn",
                "Target_PrePeakDrawdown",
                "Target_MaxAdverseExcursion",
                "Target_TimeToPeak",
            ),
            (
                "Target_ReturnAtLeast10Pct",
                "Target_MaxAdverseExcursionAtMost5Pct",
            ),
        ),
    ],
)
def test_historical_schema_columns_and_routes_are_frozen(
    version: str,
    targets: tuple[str, ...],
    quantiles: tuple[str, ...],
    classifiers: tuple[str, ...],
) -> None:
    schema = TargetNameSchema(TargetConfig(horizons=(3,), schema_version=version))
    columns = schema.for_horizon(3)

    assert schema.identity_columns == (
        "Date",
        "Symbol",
        "Horizon",
        "EntryDate",
        "EntryPrice",
        "LabelEndDate",
        "LabelAvailable",
    )
    assert schema.all_target_columns == targets
    assert columns.quantile_regression == quantiles
    assert columns.classification == classifiers
    assert columns.ranking == ("Target_Relevance",)
    assert schema.forward_path_columns == (*schema.identity_columns, *quantiles)
    assert schema.binary_outcome_columns == (
        *schema.forward_path_columns,
        *classifiers,
    )
    assert schema.dataset_columns == (*schema.identity_columns, *targets)
    for target in quantiles:
        assert schema.route_for_target(3, target) == "quantile"
    for target in classifiers:
        assert schema.route_for_target(3, target) == "classification"
    assert schema.route_for_target(3, "Target_Relevance") == "ranking"


def test_historical_forward_paths_and_binary_labels_are_frozen() -> None:
    v1 = _generated("1").iloc[0]
    v2 = _generated("2").iloc[0]

    for row in (v1, v2):
        assert row["EntryDate"] == pd.Timestamp("2024-01-02")
        assert row["EntryPrice"] == pytest.approx(100.0)
        assert row["LabelEndDate"] == pd.Timestamp("2024-01-04")
        assert bool(row["LabelAvailable"]) is True
        assert row["Target_MaxReturn"] == pytest.approx(0.10)
        assert row["Target_TimeToPeak"] == pytest.approx(2.0)
        assert row["Target_ReturnAtLeast10Pct"] == 1

    assert v1["Target_MaxDrawdown"] == pytest.approx(0.05)
    assert v1["Target_DrawdownAtMost5Pct"] == 1
    assert v2["Target_PrePeakDrawdown"] == pytest.approx(0.05)
    assert v2["Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert v2["Target_MaxAdverseExcursionAtMost5Pct"] == 0


def test_historical_formula_defaults_and_results_are_frozen() -> None:
    current = TargetConfig(horizons=(3,))
    legacy = TargetConfig(
        horizons=(3,),
        relevance_formula_version=LEGACY_RELEVANCE_FORMULA_VERSION,
    )
    assert current.relevance_return_power == pytest.approx(1.5)
    assert current.relevance_time_decay == pytest.approx(0.001)
    assert current.relevance_drawdown_weight == pytest.approx(0.2)
    assert current.relevance_input_scale == pytest.approx(100.0)
    assert legacy.relevance_input_scale == pytest.approx(1.0)

    v2 = _generated("2").iloc[0]
    v1_formula = _generated("1", formula_version="1").iloc[0]
    expected_v2 = 10.0**1.5 * np.exp(-0.001 * 2.0) / (1.0 + 0.2 * 5.0)
    expected_v1 = 0.10**1.5 * np.exp(-0.001 * 2.0) / (1.0 + 0.2 * 0.05)

    assert v2["Target_Relevance"] == pytest.approx(expected_v2)
    assert v1_formula["Target_Relevance"] == pytest.approx(expected_v1)


def test_v2_relevance_remains_pre_peak_based_not_mae_based() -> None:
    config = TargetConfig(horizons=(3,), schema_version="2")
    baseline = _generated("2")
    changed = baseline.loc[:, TargetNameSchema(config).binary_outcome_columns].copy()
    changed.loc[0, "Target_MaxAdverseExcursion"] = np.float32(0.05)
    changed.loc[0, "Target_MaxAdverseExcursionAtMost5Pct"] = 1

    regenerated = RelevanceScoreGenerator(config).generate(changed)

    assert baseline.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.30)
    assert regenerated.loc[0, "Target_MaxAdverseExcursion"] == pytest.approx(0.05)
    assert regenerated.loc[0, "Target_Relevance"] == baseline.loc[
        0, "Target_Relevance"
    ]


def test_historical_relevance_grade_policy_and_columns_are_frozen() -> None:
    for version, targets in (("1", V1_TARGETS), ("2", V2_TARGETS)):
        universe = _universe(schema_version=version)
        assert tuple(universe.dataframe.columns) == (
            *TargetNameSchema(universe.config).identity_columns,
            *targets,
            TARGET_RELEVANCE_GRADE,
        )
        grades = universe.dataframe.loc[
            universe.dataframe["LabelAvailable"], TARGET_RELEVANCE_GRADE
        ]
        assert str(grades.dtype) == "Int8"
        assert grades.between(0, 7).all()
        first_group = universe.dataframe.loc[
            universe.dataframe["LabelAvailable"]
            & universe.dataframe["Date"].eq(pd.Timestamp("2024-01-01"))
        ].set_index("Symbol")
        assert first_group.loc["A", TARGET_RELEVANCE_GRADE] == 0
        assert first_group.loc["B", TARGET_RELEVANCE_GRADE] == 7


def test_v3_relevance_grade_semantics_are_preserved() -> None:
    universe = _universe(schema_version="3", formula_version="3")

    assert tuple(universe.dataframe.columns) == (
        *TargetNameSchema(universe.config).identity_columns,
        *V3_TARGETS,
        TARGET_RELEVANCE_GRADE,
    )
    grades = universe.dataframe.loc[
        universe.dataframe["LabelAvailable"], TARGET_RELEVANCE_GRADE
    ]
    assert str(grades.dtype) == "Int8"
    assert grades.between(0, 7).all()
    first_group = universe.dataframe.loc[
        universe.dataframe["LabelAvailable"]
        & universe.dataframe["Date"].eq(pd.Timestamp("2024-01-01"))
    ].set_index("Symbol")
    assert first_group.loc["A", TARGET_RELEVANCE_GRADE] == 0
    assert first_group.loc["B", TARGET_RELEVANCE_GRADE] == 7

    # The grade is based on the cross-sectional score rank, not on the score's
    # absolute scale. The configured grade count remains unchanged for v3.
    assert universe.config.relevance_grade_count == 8


def test_historical_schema_and_formula_changes_have_distinct_cache_identities(
    tmp_path,
) -> None:
    persistence = TargetPersistence(Paths(project_root=tmp_path))
    source = _prices()
    configurations = (
        TargetConfig(horizons=(3,), relevance_formula_version="1"),
        TargetConfig(horizons=(3,), relevance_formula_version="2"),
        TargetConfig(horizons=(3,), schema_version="2"),
    )
    identities = tuple(
        persistence.identity(source, symbol="TEST", target_config=config)
        for config in configurations
    )

    assert {identity.version for identity in identities} == {TARGET_ARTIFACT_VERSION}
    assert len({identity.digest for identity in identities}) == len(identities)


def test_historical_manifest_without_formula_version_decodes_as_formula_v1(
    tmp_path,
) -> None:
    universe = _universe(schema_version="1", formula_version="1")
    written = PartitionedTargetDatasetWriter(
        Paths(project_root=tmp_path)
    ).write(universe)
    payload = json.loads(written.manifest.to_json())
    payload["target_config"].pop("relevance_formula_version")

    restored = TargetDatasetManifest.from_json(json.dumps(payload))

    assert restored.schema_version == "1"
    assert restored.target_config["relevance_formula_version"] == "1"
    assert tuple(restored.columns) == (
        *TargetNameSchema(
            TargetConfig(
                horizons=(3,),
                schema_version="1",
                relevance_formula_version="1",
                relevance_grade_count=8,
            )
        ).dataset_columns,
        TARGET_RELEVANCE_GRADE,
    )


@pytest.mark.parametrize(
    ("version", "quantile_count", "expected_total", "output_version"),
    [("1", 3, 6, "2"), ("2", 4, 7, "3")],
)
def test_historical_inference_model_coverage_and_output_schema_are_frozen(
    version: str,
    quantile_count: int,
    expected_total: int,
    output_version: str,
) -> None:
    config = DailyInferenceConfig.from_target_config(
        TargetConfig(horizons=(5, 10), schema_version=version)
    )

    assert config.expected_models_per_horizon == expected_total
    assert config.output.schema_version == output_version
    assert len(config.expected_model_keys()) == expected_total * 2
    for horizon in config.horizons:
        keys = tuple(
            key for key in config.expected_model_keys() if key.horizon == horizon
        )
        families = tuple(key.family for key in keys)
        assert families.count(ModelFamily.QUANTILE) == quantile_count
        assert families.count(ModelFamily.CLASSIFICATION) == 2
        assert families.count(ModelFamily.RANKING) == 1
    assert "TimeToPeakQ50" in config.output.columns
    if version == "1":
        assert "MaximumDrawdownQ50" in config.output.columns
        assert "PrePeakDrawdownQ50" not in config.output.columns
        assert "MaximumAdverseExcursionQ50" not in config.output.columns
    else:
        assert "MaximumDrawdownQ50" not in config.output.columns
        assert "PrePeakDrawdownQ50" in config.output.columns
        assert "MaximumAdverseExcursionQ50" in config.output.columns


@pytest.mark.parametrize(
    ("version", "output_version", "safety_target"),
    [
        ("1", "1", "Target_DrawdownAtMost5Pct"),
        ("2", "2", "Target_MaxAdverseExcursionAtMost5Pct"),
    ],
)
def test_historical_portfolio_schema_routing_is_frozen(
    version: str,
    output_version: str,
    safety_target: str,
) -> None:
    config = PortfolioConfig(target_schema_version=version)

    assert config.output.schema_version == output_version
    assert config.return_event_target == "Target_ReturnAtLeast10Pct"
    assert config.downside_safety_target == safety_target
