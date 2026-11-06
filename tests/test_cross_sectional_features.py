"""Focused tests for universe-level cross-sectional feature generation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from config.paths import Paths
from src.features.base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from src.features.cross_sectional import (
    CrossSectionalConfig,
    CrossSectionalFeatures,
    Market,
)
from src.features.cross_sectional_pipeline import CrossSectionalFeaturePipeline
from src.features.pipeline import FeaturePipeline, FeaturePipelineConfig
from src.features.universe_pipeline import UniverseFeatureConfig, UniverseFeaturePipeline


class ReturnFeature(BaseFeatureGenerator):
    def __init__(self) -> None:
        super().__init__(
            FeatureMetadata(name="ReturnFeature", category="momentum")
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        result = df.copy()
        returns = result[CLOSE].pct_change().fillna(0.0)
        result["ROC_3"] = returns
        result["ROC_5"] = returns
        return result


def _panel() -> pd.DataFrame:
    symbols = tuple("ABCDEF")
    return pd.DataFrame(
        {
            "Date": pd.to_datetime(["2024-01-01"] * len(symbols)),
            "Symbol": symbols,
            "Sector": ["Bank"] * 3 + ["Metal"] * 3,
            "ROC_3": np.arange(1.0, 7.0),
            "ROC_5": np.arange(2.0, 8.0),
            "RelativeVolume20": np.arange(2.0, 8.0),
            "ATRRatio14": np.arange(0.06, 0.0, -0.01),
            "TrendConsistency": np.arange(1.0, 7.0),
        }
    )


def test_cross_sectional_transform_completes_sector_and_weighted_stages() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            minimum_sector_symbols=3,
            minimum_valid_fraction=1.0,
            strict_source_columns=False,
        )
    )

    result = generator.transform(_panel())

    expected = {
        "CS_TechnicalStrengthScore",
        "CS_SectorReturnLeadershipScore",
        "CS_SectorTechnicalLeadershipScore",
        "CS_SectorLeadershipScore",
    }
    assert expected.issubset(result.columns)
    assert expected.issubset(generator.feature_columns)
    assert result[list(expected)].notna().all().all()


@pytest.mark.parametrize("fail", [False, True])
def test_group_progress_counts_only_completed_groups(monkeypatch, fail):
    events = []
    monkeypatch.setattr("src.features.cross_sectional.phase",
                        lambda operation, **kwargs: events.append((operation, kwargs)))
    generator = CrossSectionalFeatures(CrossSectionalConfig(
        minimum_symbols=3, minimum_sector_symbols=3, strict_source_columns=False))
    if fail:
        def broken(*args):
            raise RuntimeError("group failed")
        monkeypatch.setattr(generator, "_volatility_risk_features", broken)
        with pytest.raises(RuntimeError, match="group failed"):
            generator.transform(_panel())
    else:
        generator.transform(_panel())
    counts = [event["completed"] for _, event in events
              if event.get("task") == "cross_sectional_groups"]
    assert counts == sorted(counts)
    assert counts[-1] == (2 if fail else 7)
    assert all(event["total"] == 7 for _, event in events
               if event.get("task") == "cross_sectional_groups")


def test_sector_leadership_is_ranked_independently_within_each_sector() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            minimum_sector_symbols=3,
            strict_source_columns=False,
        )
    )

    result = generator.transform(_panel())
    by_symbol = result.set_index("Symbol")["CS_SectorReturnLeadershipScore"]

    assert by_symbol["A"] == pytest.approx(0.0)
    assert by_symbol["C"] == pytest.approx(1.0)
    assert by_symbol["D"] == pytest.approx(0.0)
    assert by_symbol["F"] == pytest.approx(1.0)


def test_market_ranks_use_zero_one_endpoints() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            strict_source_columns=False,
        )
    )

    result = generator.transform(_panel()).set_index("Symbol")

    assert result.loc["A", "CS_ROC_3_Rank"] == pytest.approx(0.0)
    assert result.loc["F", "CS_ROC_3_Rank"] == pytest.approx(1.0)
    assert result.loc["A", "CS_ATRRatio14_SafetyRank"] == pytest.approx(0.0)
    assert result.loc["F", "CS_ATRRatio14_SafetyRank"] == pytest.approx(1.0)


def test_tied_ranks_are_neutral_to_panel_row_order() -> None:
    panel = _panel()
    panel["ROC_3"] = [1.0, 1.0, 2.0, 3.0, 3.0, 4.0]
    config = CrossSectionalConfig(
        minimum_symbols=3,
        strict_source_columns=False,
    )
    original = CrossSectionalFeatures(config).transform(panel)
    permuted = CrossSectionalFeatures(config).transform(
        panel.sample(frac=1.0, random_state=42).reset_index(drop=True)
    )

    original_rank = original.set_index("Symbol")["CS_ROC_3_Rank"].sort_index()
    permuted_rank = permuted.set_index("Symbol")["CS_ROC_3_Rank"].sort_index()

    pd.testing.assert_series_equal(original_rank, permuted_rank)
    assert original_rank["A"] == original_rank["B"] == pytest.approx(0.0)
    assert original_rank["D"] == original_rank["E"]


def test_constant_rank_group_receives_neutral_score() -> None:
    panel = _panel()
    panel["ROC_3"] = 1.0
    result = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            strict_source_columns=False,
        )
    ).transform(panel)

    assert result["CS_ROC_3_Rank"].eq(0.5).all()


def test_percentile_rank_has_market_and_sector_endpoints() -> None:
    panel = _panel()
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            minimum_sector_symbols=3,
            minimum_valid_fraction=1.0,
            minimum_sector_valid_fraction=1.0,
            strict_source_columns=False,
        )
    )
    cache = generator._build_cache(panel)

    market_rank = generator._percentile_rank(panel["ROC_3"], cache)
    sector_rank = generator._percentile_rank(
        panel["ROC_3"], cache, market=Market.SECTOR
    )
    constant_rank = generator._percentile_rank(
        pd.Series(1.0, index=panel.index), cache
    )

    assert market_rank.tolist() == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert sector_rank.tolist() == pytest.approx([0.0, 0.5, 1.0, 0.0, 0.5, 1.0])
    assert constant_rank.eq(0.5).all()


def test_transform_rejects_existing_generated_feature_columns() -> None:
    panel = _panel()
    panel["CS_ROC_3_Rank"] = -1.0

    with pytest.raises(ValueError, match="would be overwritten"):
        CrossSectionalFeatures(
            CrossSectionalConfig(
                minimum_symbols=3,
                strict_source_columns=False,
            )
        ).transform(panel)


def test_collision_detection_uses_the_configured_output_prefix() -> None:
    panel = _panel()
    panel["Universe_ROC_3_Rank"] = -1.0

    with pytest.raises(ValueError, match="would be overwritten"):
        CrossSectionalFeatures(
            CrossSectionalConfig(
                feature_prefix="Universe",
                minimum_symbols=3,
                strict_source_columns=False,
            )
        ).transform(panel)


def test_sanitization_preserves_source_values_and_original_index_order() -> None:
    panel = _panel()
    panel.index = pd.Index([60, 10, 50, 20, 40, 30], name="row_id")
    panel["RawSignal"] = [np.inf, 1.0, 2.0, 3.0, 4.0, -np.inf]
    original = panel.copy(deep=True)
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            strict_source_columns=False,
            fillna=True,
        )
    )

    result = generator.transform(panel)

    pd.testing.assert_frame_equal(result[list(original.columns)], original)
    assert result.index.equals(original.index)
    pd.testing.assert_frame_equal(panel, original)


def test_sanitization_only_replaces_generated_infinities() -> None:
    frame = pd.DataFrame(
        {
            "Source": [np.inf, -np.inf],
            "Generated": [np.inf, -np.inf],
        }
    )

    result = CrossSectionalFeatures._sanitize(frame, ("Generated",))

    assert np.isinf(result["Source"]).all()
    assert result["Generated"].isna().all()


def test_panel_contract_requires_unique_index_and_date_symbol_pairs() -> None:
    duplicate_index = _panel()
    duplicate_index.index = [0, 0, 1, 2, 3, 4]
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(minimum_symbols=3, strict_source_columns=False)
    )

    with pytest.raises(ValueError, match="index must be unique"):
        generator.transform(duplicate_index)

    duplicate_observation = _panel()
    duplicate_observation.loc[1, ["Date", "Symbol"]] = duplicate_observation.loc[
        0, ["Date", "Symbol"]
    ]
    with pytest.raises(ValueError, match="date-symbol pair must be unique"):
        generator.transform(duplicate_observation)


def test_panel_contract_requires_normalized_datetime_dates() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(minimum_symbols=3, strict_source_columns=False)
    )
    strings = _panel()
    strings["Date"] = strings["Date"].dt.strftime("%Y-%m-%d")
    with pytest.raises(TypeError, match="datetime64"):
        generator.transform(strings)

    intraday = _panel()
    intraday["Date"] = intraday["Date"] + pd.Timedelta(hours=12)
    with pytest.raises(ValueError, match="normalized daily dates"):
        generator.transform(intraday)


def test_symbol_temporal_difference_uses_chronological_order() -> None:
    panel = pd.DataFrame(
        {
            "Date": pd.to_datetime(
                ["2024-01-02", "2024-01-01", "2024-01-02", "2024-01-01"]
            ),
            "Symbol": ["A", "A", "B", "B"],
        },
        index=[40, 10, 30, 20],
    )
    values = pd.Series([0.4, 0.1, 0.9, 0.5], index=panel.index)
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(minimum_symbols=2, strict_source_columns=False)
    )
    generator._validate(panel)

    difference = generator._symbol_difference(panel, values, periods=1)

    assert difference.index.equals(panel.index)
    assert np.isnan(difference.loc[10])
    assert difference.loc[40] == pytest.approx(0.3)
    assert np.isnan(difference.loc[20])
    assert difference.loc[30] == pytest.approx(0.4)


def test_disabled_feature_families_do_not_require_their_source_columns() -> None:
    config = CrossSectionalConfig(
        minimum_symbols=3,
        include_return_ranks=False,
        include_return_zscores=False,
        include_excess_returns=False,
        include_momentum_ranks=False,
        include_momentum_zscores=False,
        include_volume_ranks=False,
        include_volume_zscores=False,
        include_liquidity_ranks=False,
        include_liquidity_zscores=False,
        include_liquidity_excess=False,
        include_volatility_ranks=False,
        include_volatility_zscores=False,
        include_volatility_excess=False,
        include_downside_risk_ranks=False,
        include_downside_risk_zscores=False,
        include_risk_adjusted_ranks=False,
        include_risk_adjusted_zscores=False,
        include_technical_ranks=False,
        include_technical_zscores=False,
        include_technical_excess=False,
    )
    panel = _panel().loc[:, ["Date", "Symbol", "Sector"]]

    result = CrossSectionalFeatures(config).transform(panel)

    assert "CS_ROC_3_Rank" not in result
    assert "CS_VOL_RelativeVolume20_Rank" not in result
    assert "CS_ATRRatio14_SafetyRank" not in result
    assert "CS_TrendAlignment_StrengthRank" not in result
    assert "CS_CrossSectionalOpportunityScore" in result


def test_repeated_direct_calls_reset_generated_feature_identity() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            strict_source_columns=False,
        )
    )

    first = generator.transform(_panel())
    assert "CS_ROC_3_Rank" in first
    second = generator.transform(_panel().drop(columns=["ROC_3", "ROC_5"]))

    assert "CS_ROC_3_Rank" not in second
    assert "CS_ROC_3_Rank" not in generator.feature_columns


@pytest.mark.parametrize(
    "kwargs",
    [
        {"include_return_ranks": 1},
        {"require_sector_column": 1},
        {"minimum_symbols": 3.0},
        {"minimum_valid_fraction": np.inf},
        {"technical_group_weights": (0.3, 0.2, np.nan, 0.5)},
        {"rank_momentum_windows": (1, 1)},
        {"rank_stability_windows": (5, True)},
        {"relative_acceleration_windows": ((5, 20), (5, 20))},
        {"return_feature_columns": ["ROC_3"]},
    ],
)
def test_cross_sectional_configuration_rejects_ambiguous_values(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        CrossSectionalConfig(**kwargs)  # type: ignore[arg-type]


def test_sector_stage_is_optional_when_sector_column_is_absent() -> None:
    generator = CrossSectionalFeatures(
        CrossSectionalConfig(
            minimum_symbols=3,
            strict_source_columns=False,
        )
    )

    result = generator.transform(_panel().drop(columns="Sector"))

    assert "CS_SectorReturnLeadershipScore" not in result
    assert "CS_SectorTechnicalLeadershipScore" not in result


def test_default_strict_source_schema_executes_all_feature_families() -> None:
    config = CrossSectionalConfig(
        minimum_symbols=3,
        minimum_sector_symbols=3,
        minimum_valid_fraction=1.0,
    )
    source_groups = (
        config.return_feature_columns,
        config.momentum_feature_columns,
        config.volume_feature_columns,
        config.liquidity_feature_columns,
        config.volatility_feature_columns,
        config.downside_risk_feature_columns,
        config.risk_adjusted_feature_columns,
        config.trend_feature_columns,
        config.moving_average_feature_columns,
        config.support_resistance_feature_columns,
        config.ichimoku_feature_columns,
    )
    source_columns = tuple(
        dict.fromkeys(column for group in source_groups for column in group)
    )
    panel = pd.DataFrame(
        {
            DATE_COLUMN: pd.to_datetime(["2024-01-01"] * 6),
            "Symbol": tuple("ABCDEF"),
            "Sector": ["Bank"] * 3 + ["Metal"] * 3,
            **{
                column: np.arange(1.0 + offset, 7.0 + offset)
                for offset, column in enumerate(source_columns)
            },
        }
    )

    result = CrossSectionalFeatures(config).transform(panel)

    expected = {
        "CS_MOM_ROC3_Rank",
        "CS_VOL_VolumeCompositeScore_Rank",
        "CS_VOL_Turnover_LiquidityRank",
        "CS_VOLA_RealizedVol20_SafetyRank",
        "CS_RISK_CVaR95_20_SafetyRank",
        "CS_RISK_EfficiencyRatio20_QualityRank",
        "CS_MA_EMAAlignmentScore_StrengthRank",
        "CS_SR_SupportQuality20_StrengthRank",
        "CS_ICH_IchimokuTrendStrength_StrengthRank",
        "CS_CrossSectionalOpportunityScore",
    }
    assert expected.issubset(result.columns)
    assert result[list(expected)].notna().all().all()


def test_custom_prefix_propagates_through_composites_and_intelligence() -> None:
    source_columns = tuple(_panel().columns)
    config = CrossSectionalConfig(
        feature_prefix="Universe",
        minimum_symbols=3,
        minimum_sector_symbols=3,
        strict_source_columns=False,
    )

    result = CrossSectionalFeatures(config).transform(_panel())
    generated = tuple(column for column in result.columns if column not in source_columns)

    assert config.return_rank_columns == (
        "Universe_ROC_3_Rank",
        "Universe_ROC_5_Rank",
    )
    assert config.opportunity_source_column == (
        "Universe_CrossSectionalOpportunityScore"
    )
    assert "Universe_CrossSectionalOpportunityScore" in generated
    assert "Universe_OpportunityRank" in generated
    assert not any(column.startswith("CS_") for column in generated)


def test_custom_prefix_preserves_explicit_component_overrides() -> None:
    config = CrossSectionalConfig(
        feature_prefix="Universe",
        return_rank_columns=("ExternalReturnRank",),
        opportunity_source_column="ExternalOpportunity",
    )

    assert config.return_rank_columns == ("ExternalReturnRank",)
    assert config.opportunity_source_column == "ExternalOpportunity"


def test_panel_pipeline_consumes_universe_pipeline_output() -> None:
    dates = pd.to_datetime(["2024-01-01", "2024-01-02"])
    universe = {
        symbol: pd.DataFrame(
            {
                DATE_COLUMN: dates,
                OPEN: [base, base + 1.0],
                HIGH: [base + 1.0, base + 2.0],
                LOW: [base - 1.0, base],
                CLOSE: [base, base + gain],
                "Sector": ["Bank", "Bank"],
            }
        )
        for symbol, base, gain in (
            ("A", 10.0, 1.0),
            ("B", 20.0, 4.0),
            ("C", 30.0, 9.0),
        )
    }
    symbol_pipeline = UniverseFeaturePipeline(
        (ReturnFeature,),
        config=UniverseFeatureConfig(max_workers=1),
    )
    symbol_features = symbol_pipeline.transform(universe)
    panel_pipeline = CrossSectionalFeaturePipeline(
        CrossSectionalFeatures(
            CrossSectionalConfig(
                minimum_symbols=3,
                minimum_sector_symbols=3,
                strict_source_columns=False,
            )
        )
    )

    result = panel_pipeline.transform(symbol_features)

    assert len(result.dataframe) == 6
    assert set(result.dataframe["Symbol"]) == set(universe)
    assert result.feature_groups["momentum"] == ["ROC_3", "ROC_5"]
    assert "CS_ROC_3_Rank" in result.feature_groups["cross_sectional"]
    assert result.feature_owners["ROC_3"] == "ReturnFeature"
    assert result.feature_owners["CS_ROC_3_Rank"] == "CrossSectionalFeatures"
    assert result.metadata["universe_symbols"] == ("A", "B", "C")


def test_single_symbol_pipeline_rejects_cross_sectional_generator() -> None:
    with pytest.raises(TypeError, match="CrossSectionalFeaturePipeline"):
        FeaturePipeline().add(CrossSectionalFeatures())


def test_generator_exposes_its_validated_configuration() -> None:
    config = CrossSectionalConfig(
        minimum_symbols=3,
        strict_source_columns=False,
    )
    generator = CrossSectionalFeatures(config)

    assert generator.config is config


def test_panel_pipeline_uses_validated_feature_cache(tmp_path) -> None:
    frames = {
        symbol: _panel().loc[lambda frame: frame["Symbol"].eq(symbol)].drop(
            columns="Symbol"
        )
        for symbol in tuple("ABCDEF")
    }
    pipeline = CrossSectionalFeaturePipeline(
        CrossSectionalFeatures(
            CrossSectionalConfig(
                minimum_symbols=3,
                minimum_sector_symbols=3,
                strict_source_columns=False,
            )
        ),
        paths=Paths(project_root=tmp_path),
        pipeline_config=FeaturePipelineConfig(
            cached_generators=("CrossSectionalFeatures",)
        ),
    )

    first = pipeline.transform(frames)
    second = pipeline.transform(frames)

    pd.testing.assert_frame_equal(first.dataframe, second.dataframe)
    assert pipeline.history[0].cached
    assert pipeline.history[0].cache_namespace == "feature_generator"
