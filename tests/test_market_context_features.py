"""Focused pipeline, identity, and causality tests for market context."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN, VOLUME
from config.paths import Paths
from src.features.base import FeatureContext
from src.features.causality import assert_prefix_invariant
from src.features.market_context import (
    MARKET_FINGERPRINT_IDENTITY_KEY,
    MARKET_FRAME_CONTEXT_KEY,
    MarketContextConfig,
    MarketContextFeatures,
)
from src.features.pipeline import FeaturePipeline, FeaturePipelineConfig


def _inputs(rows: int = 100) -> tuple[pd.DataFrame, pd.DataFrame]:
    index = pd.date_range("2021-01-01", periods=rows, freq="D")
    position: np.ndarray = np.arange(rows, dtype=np.float64)
    stock_close = 100.0 + 0.12 * position + np.sin(position / 6.0)
    market_close = 1_000_000.0 + 850.0 * position + 20_000.0 * np.sin(
        position / 11.0
    )
    stock = pd.DataFrame(
        {
            OPEN: stock_close - 0.3,
            HIGH: stock_close + 1.0,
            LOW: stock_close - 1.0,
            CLOSE: stock_close,
            VOLUME: 1_000_000.0 + 20_000.0 * np.cos(position / 5.0),
        },
        index=index,
    )
    market = pd.DataFrame(
        {
            "TEDPIX_Close": market_close,
            "EqualWeight_Close": 500_000.0 + 500.0 * position,
            "AdvanceCount": 300.0 + 30.0 * np.sin(position / 4.0),
            "DeclineCount": 250.0 + 25.0 * np.cos(position / 4.0),
            "UpVolume": 5_000_000.0 + 100_000.0 * np.sin(position / 3.0),
            "DownVolume": 4_500_000.0 + 90_000.0 * np.cos(position / 3.0),
            "MarketTurnover": 50_000_000.0 + 1_000_000.0 * np.sin(position / 7.0),
            "MoneyFlow": 2_000_000.0 * np.sin(position / 8.0),
        },
        index=index,
    )
    return stock, market


def test_direct_api_generates_complete_default_feature_set() -> None:
    stock, market = _inputs()
    original = stock.copy(deep=True)
    generator = MarketContextFeatures()

    result = generator.transform_with_market(stock, market)
    generated = result.columns.difference(stock.columns)

    assert len(generated) == 26
    assert {
        "TEDPIXReturn5",
        "RelativeEqualWeight20",
        "BreadthStrength",
        "RelativeLiquidity20",
        "BullMarketProbability",
        "MarketOpportunityScore",
    }.issubset(result.columns)
    assert tuple(generator.generated_features) == generator._expected_feature_names()
    assert all(result[column].dtype == np.dtype("float32") for column in generated)
    assert not np.isinf(result.loc[:, generated].to_numpy()).any()
    probability_sum = result[
        [
            "BullMarketProbability",
            "BearMarketProbability",
            "SidewaysMarketProbability",
        ]
    ].sum(axis=1, min_count=3)
    assert np.allclose(probability_sum.dropna(), 1.0, atol=1e-6)
    pd.testing.assert_frame_equal(stock, original)


def test_feature_pipeline_supplies_market_data_through_context() -> None:
    stock, market = _inputs()
    context = MarketContextFeatures.build_context(
        market,
        FeatureContext(identity={"symbol": "TEST"}),
    )
    pipeline = FeaturePipeline(context=context)
    pipeline.add(MarketContextFeatures())

    result = pipeline.transform(stock)

    assert len(result.feature_groups["market_context"]) == 26
    assert result.feature_owners["MarketTrendStrength"] == "MarketContextFeatures"
    assert context.identity["symbol"] == "TEST"
    assert MARKET_FRAME_CONTEXT_KEY in context.cache
    assert MARKET_FINGERPRINT_IDENTITY_KEY in context.identity


def test_market_context_is_validated_before_persistent_cache_lookup(tmp_path) -> None:
    stock, market = _inputs()
    context = MarketContextFeatures.build_context(market)
    pipeline = FeaturePipeline(
        context=context,
        paths=Paths(project_root=tmp_path),
        config=FeaturePipelineConfig(cached_generators=("MarketContextFeatures",)),
    )
    pipeline.add(MarketContextFeatures())
    pipeline.transform(stock)
    pipeline.transform(stock)

    assert pipeline.history[0].cached

    bound_market = context.cache[MARKET_FRAME_CONTEXT_KEY]
    assert isinstance(bound_market, pd.DataFrame)
    bound_market["TEDPIX_Close"] = bound_market["TEDPIX_Close"].astype(float) * 2.0

    with pytest.raises(ValueError, match="fingerprint is missing or stale"):
        pipeline.transform(stock)


def test_context_builder_copies_existing_context_without_mutating_it() -> None:
    _, market = _inputs()
    original = FeatureContext(
        cache={"scratch": 1},
        metadata={"purpose": "test"},
        identity={"symbol": "A"},
    )

    bound = MarketContextFeatures.build_context(market, original)

    assert MARKET_FRAME_CONTEXT_KEY not in original.cache
    assert MARKET_FINGERPRINT_IDENTITY_KEY not in original.identity
    assert bound.cache["scratch"] == 1
    assert bound.metadata["purpose"] == "test"
    assert bound.identity["symbol"] == "A"


def test_group_selection_controls_required_schema_and_outputs() -> None:
    stock, market = _inputs(40)
    breadth_columns = [
        "AdvanceCount",
        "DeclineCount",
        "UpVolume",
        "DownVolume",
    ]
    config = MarketContextConfig(
        include_market_trend=False,
        include_relative_strength=False,
        include_breadth=True,
        include_liquidity=False,
        include_regime=False,
    )
    stock = stock.drop(columns=VOLUME)
    market = market.loc[:, breadth_columns]

    result = MarketContextFeatures(config).transform_with_market(stock, market)

    assert tuple(result.columns.difference(stock.columns)) == (
        "AdvanceRatio",
        "BreadthBalance",
        "BreadthStrength",
        "UpVolumeRatio",
        "VolumeBalance",
    )


def test_all_configured_liquidity_windows_are_honored() -> None:
    stock, market = _inputs()
    config = MarketContextConfig(
        liquidity_windows=(5, 15),
        include_market_trend=False,
        include_relative_strength=False,
        include_breadth=False,
        include_liquidity=True,
        include_regime=False,
    )

    result = MarketContextFeatures(config).transform_with_market(stock, market)

    assert {
        "MarketTurnoverZ5",
        "MoneyFlowZ5",
        "RelativeLiquidity5",
        "MarketTurnoverZ15",
        "MoneyFlowZ15",
        "RelativeLiquidity15",
        "LiquidityLeadershipScore",
    } == set(result.columns.difference(stock.columns))


def test_market_context_outputs_are_prefix_invariant() -> None:
    stock, market = _inputs(100)
    stock.loc[stock.index[75]:, [OPEN, HIGH, LOW, CLOSE, VOLUME]] *= 10.0
    market.loc[market.index[75]:, :] *= 10.0

    def transform(value: pd.DataFrame) -> pd.DataFrame:
        aligned_market = market.loc[value.index]
        return MarketContextFeatures().transform_with_market(value, aligned_market)

    assert_prefix_invariant(transform, stock, prefix_rows=75)


def test_missing_or_unbound_market_context_has_actionable_error() -> None:
    stock, _ = _inputs()

    with pytest.raises(TypeError, match="build_context"):
        MarketContextFeatures().transform(stock)
    with pytest.raises(ValueError, match="does not contain a market DataFrame"):
        MarketContextFeatures().transform(stock, FeatureContext())


def test_configuration_rejects_an_empty_feature_selection() -> None:
    with pytest.raises(ValueError, match="At least one"):
        MarketContextConfig(
            include_market_trend=False,
            include_relative_strength=False,
            include_breadth=False,
            include_liquidity=False,
            include_regime=False,
        )
