"""Focused regression tests for the candlestick feature generator."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.features.candlestick import CandlestickConfig, CandlestickFeatures


def _frame(rows: int = 24) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    close = pd.Series(100.0 + np.arange(rows) * 0.25, index=index)
    return pd.DataFrame(
        {
            "Open": close - 0.1,
            "High": close + 0.8,
            "Low": close - 0.8,
            "Close": close,
        },
        index=index,
    )


@pytest.mark.parametrize(
    ("overrides", "error", "message"),
    [
        ({"float_dtype": "float16"}, ValueError, "float_dtype"),
        ({"float_dtype": "not-a-dtype"}, TypeError, "float_dtype"),
        ({"int_dtype": "uint16"}, ValueError, "signed integer"),
        ({"int_dtype": "float64"}, ValueError, "signed integer"),
        ({"int_dtype": "not-a-dtype"}, TypeError, "int_dtype"),
        (
            {"strict_range_validation": "yes"},
            TypeError,
            "strict_range_validation",
        ),
        (
            {"persistence_windows": (5, 3)},
            ValueError,
            "persistence_windows",
        ),
        (
            {"pattern_ewm_span": 0},
            ValueError,
            "pattern_ewm_span",
        ),
        (
            {"binary_score_threshold": 1.1},
            ValueError,
            "binary_score_threshold",
        ),
        (
            {"small_shadow_ratio_threshold": 0.70},
            ValueError,
            "Shadow thresholds",
        ),
        (
            {"strong_body_ratio_threshold": 0.80},
            ValueError,
            "Body thresholds",
        ),
    ],
)
def test_candlestick_config_rejects_unsupported_values(
    overrides: dict[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        CandlestickConfig(**overrides)


def test_candlestick_config_normalizes_supported_dtype_aliases() -> None:
    config = CandlestickConfig(float_dtype="f8", int_dtype="i4")

    assert config.float_dtype == "float64"
    assert config.int_dtype == "int32"


def test_candlestick_configured_dtypes_control_all_generated_outputs() -> None:
    frame = _frame()
    generator = CandlestickFeatures(
        CandlestickConfig(float_dtype="float64", int_dtype="int16")
    )

    # Warning cleanup is a separate review finding; it must not obscure the
    # dtype contract under test here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = generator.transform(frame)

    generated = result.loc[:, generator.generated_features]
    floating = generated.select_dtypes(include=["floating"])
    integer = generated.select_dtypes(include=["integer"])

    assert not floating.empty
    assert not integer.empty
    assert floating.dtypes.eq(np.dtype("float64")).all()
    assert integer.dtypes.eq(np.dtype("int16")).all()
    assert result["CND_DojiScore"].dtype == "float64"
    assert result["CND_Doji"].dtype == "int16"


def test_multi_candle_features_preserve_structural_warmup() -> None:
    frame = _frame()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CandlestickFeatures().transform(frame)

    double_features = (
        "BullishEngulfingScore",
        "BullishEngulfing",
        "BearishHaramiScore",
        "BearishHarami",
        "BullishDoublePatternScore",
        "BearishDoublePatternScore",
    )
    triple_features = (
        "MorningStarScore",
        "MorningStar",
        "ThreeInsideDownScore",
        "ThreeInsideDown",
        "BullishTriplePatternScore",
        "BearishTriplePatternScore",
    )

    assert result["CND_DojiScore"].notna().all()
    assert result.loc[:, [f"CND_{name}" for name in double_features]].iloc[0].isna().all()
    assert (
        result.loc[:, [f"CND_{name}" for name in triple_features]]
        .iloc[:2]
        .isna()
        .all()
        .all()
    )
    assert result["CND_BullishDoublePatternScore"].iloc[1:].notna().all()
    assert result["CND_BullishTriplePatternScore"].iloc[2:].notna().all()


def test_pattern_intelligence_uses_only_available_pattern_families() -> None:
    frame = _frame()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CandlestickFeatures().transform(frame)

    bullish_single = result.loc[
        frame.index[0],
        [
            "CND_HammerScore",
            "CND_DragonflyDojiScore",
            "CND_InvertedHammerScore",
            "CND_BullishMarubozuScore",
        ],
    ]
    bearish_single = result.loc[
        frame.index[0],
        [
            "CND_HangingManScore",
            "CND_GravestoneDojiScore",
            "CND_ShootingStarScore",
            "CND_BearishMarubozuScore",
        ],
    ]

    assert result["CND_BullishPatternMean"].iloc[0] == pytest.approx(
        bullish_single.mean()
    )
    assert result["CND_BearishPatternMean"].iloc[0] == pytest.approx(
        bearish_single.mean()
    )
    assert result["CND_BullishPatternStrength"].iloc[0] == pytest.approx(
        bullish_single.sum()
    )
    assert result["CND_BearishPatternStrength"].iloc[0] == pytest.approx(
        bearish_single.sum()
    )


def test_bearish_harami_requires_current_body_inside_previous_bullish_body() -> None:
    index = pd.date_range("2024-08-01", periods=4, name="Date")
    frame = pd.DataFrame(
        {
            # Rows 0-1 form a valid bearish Harami. Rows 2-3 instead form a
            # bearish engulfing body and must not be accepted as Harami.
            "Open": [10.0, 12.5, 10.0, 14.5],
            "High": [15.0, 14.0, 15.0, 15.0],
            "Low": [9.0, 10.0, 9.0, 9.0],
            "Close": [14.0, 12.0, 14.0, 9.5],
        },
        index=index,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CandlestickFeatures().transform(frame)

    assert result["CND_BearishHaramiScore"].iloc[1] > 0.7
    assert result["CND_BearishHarami"].iloc[1] == 1
    assert result["CND_BearishHaramiScore"].iloc[3] == 0.0
    assert result["CND_BearishHarami"].iloc[3] == 0
    assert result["CND_BearishEngulfingScore"].iloc[3] > 0.0


@pytest.mark.parametrize(
    ("direction", "valid_ohlc", "invalid_ohlc"),
    [
        (
            "Up",
            {
                "Open": [14.0, 11.0, 12.0],
                "High": [15.0, 13.0, 16.0],
                "Low": [9.0, 10.0, 11.0],
                "Close": [10.0, 12.0, 15.0],
            },
            {
                "Open": [14.0, 9.0, 12.0],
                "High": [15.0, 13.0, 16.0],
                "Low": [9.0, 8.0, 11.0],
                "Close": [10.0, 12.0, 15.0],
            },
        ),
        (
            "Down",
            {
                "Open": [10.0, 13.0, 12.0],
                "High": [15.0, 14.0, 13.0],
                "Low": [9.0, 11.0, 8.0],
                "Close": [14.0, 12.0, 9.0],
            },
            {
                "Open": [10.0, 15.0, 12.0],
                "High": [15.0, 16.0, 13.0],
                "Low": [9.0, 11.0, 8.0],
                "Close": [14.0, 12.0, 9.0],
            },
        ),
    ],
)
def test_three_inside_requires_a_contained_second_body(
    direction: str,
    valid_ohlc: dict[str, list[float]],
    invalid_ohlc: dict[str, list[float]],
) -> None:
    index = pd.date_range("2024-09-01", periods=3, name="Date")
    valid_frame = pd.DataFrame(valid_ohlc, index=index)
    invalid_frame = pd.DataFrame(invalid_ohlc, index=index)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        valid = CandlestickFeatures().transform(valid_frame)
        invalid = CandlestickFeatures().transform(invalid_frame)

    score = f"CND_ThreeInside{direction}Score"
    signal = f"CND_ThreeInside{direction}"
    assert valid[score].iloc[2] > 0.0
    assert invalid[score].iloc[2] == 0.0
    assert invalid[signal].iloc[2] == 0


def test_marubozu_direction_is_routed_to_the_matching_aggregate() -> None:
    index = pd.date_range("2024-10-01", periods=2, name="Date")
    frame = pd.DataFrame(
        {
            "Open": [10.0, 14.0],
            "High": [14.0, 14.0],
            "Low": [10.0, 10.0],
            "Close": [14.0, 10.0],
        },
        index=index,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CandlestickFeatures().transform(frame)

    assert result["CND_MarubozuScore"].eq(1.0).all()
    assert result["CND_Marubozu"].eq(1).all()

    assert result["CND_BullishMarubozuScore"].tolist() == [1.0, 0.0]
    assert result["CND_BullishMarubozu"].tolist() == [1, 0]
    assert result["CND_BearishMarubozuScore"].tolist() == [0.0, 1.0]
    assert result["CND_BearishMarubozu"].tolist() == [0, 1]

    assert result["CND_BullishSinglePatternScore"].iloc[0] == 1.0
    assert result["CND_BearishSinglePatternScore"].iloc[1] == 1.0


def test_ratio_and_stability_features_are_bounded_and_well_conditioned() -> None:
    index = pd.date_range("2024-11-01", periods=20, name="Date")
    close = pd.Series(100.0, index=index)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
        },
        index=index,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = CandlestickFeatures().transform(frame)

    ratio = result["CND_BullBearRatio"]
    stability = result["CND_PatternStability10"]
    volatility = result["CND_PatternVolatility10"]

    assert ratio.between(0.0, 1.0).all()
    assert np.isfinite(ratio).all()
    assert stability.dropna().between(0.0, 1.0).all()
    assert np.isfinite(stability.dropna()).all()
    assert volatility.iloc[9:].eq(0.0).all()
    assert stability.iloc[9:].eq(1.0).all()

    total_strength = (
        result["CND_BullishPatternStrength"]
        + result["CND_BearishPatternStrength"]
    )
    nonzero = total_strength != 0.0
    expected_share = (
        result.loc[nonzero, "CND_BullishPatternStrength"]
        / total_strength.loc[nonzero]
    )
    pd.testing.assert_series_equal(
        ratio.loc[nonzero],
        expected_share.astype(ratio.dtype),
        check_names=False,
    )
    assert ratio.loc[~nonzero].eq(0.5).all()


def test_candlestick_runtime_emits_no_warnings() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = CandlestickFeatures().transform(_frame())

    assert len(result.columns) > len(_frame().columns)


def test_configured_intelligence_horizons_control_names_and_warmup() -> None:
    config = CandlestickConfig(
        persistence_windows=(2, 4),
        pattern_ewm_span=3,
        pattern_volatility_window=4,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = CandlestickFeatures(config).transform(_frame())

    for name in (
        "CND_BullishPersistence2",
        "CND_BearishPersistence4",
        "CND_BullishPatternEWM3",
        "CND_BearishPatternEWM3",
        "CND_PatternVolatility4",
        "CND_PatternStability4",
    ):
        assert name in result

    for default_name in (
        "CND_BullishPersistence5",
        "CND_BullishPatternEWM5",
        "CND_PatternVolatility10",
        "CND_PatternStability10",
    ):
        assert default_name not in result

    assert result["CND_PatternVolatility4"].iloc[:3].isna().all()
    assert result["CND_PatternStability4"].iloc[:3].isna().all()


def test_bounded_candlestick_features_have_effective_range_contracts() -> None:
    class RecordingFeatures(CandlestickFeatures):
        def __init__(self) -> None:
            super().__init__()
            self.contracts: dict[
                str,
                tuple[bool, tuple[float | None, float | None] | None],
            ] = {}

        def _add_feature(self, df, name, values, **kwargs) -> None:  # type: ignore[no-untyped-def]
            normalized, valid_range = self._feature_contract(name)
            self.contracts[name] = (normalized, valid_range)
            super()._add_feature(df, name, values, **kwargs)

    generator = RecordingFeatures()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        generator.transform(_frame())

    for name in (
        "DojiScore",
        "Doji",
        "BullishEngulfingScore",
        "BullishEngulfing",
        "MorningStarScore",
        "MorningStar",
        "BullBearRatio",
        "PatternAgreement",
        "BullishPersistence",
        "PatternStability",
        "PatternConfidence",
    ):
        assert generator.contracts[name] == (True, (0.0, 1.0))

    for name in (
        "BullishPatternCount",
        "BullishPatternStrength",
        "BullishPatternEWM",
        "PatternVolatility",
    ):
        assert generator.contracts[name] == (False, (0.0, None))

    assert generator.contracts["CandlestickSentiment"] == (False, None)
    assert generator.contracts["CandlestickMLScore"] == (False, None)
    assert generator.contracts["BestBullishFamily"] == (False, (-1.0, 2.0))


def test_best_pattern_family_has_explicit_none_sentinel_and_mapping() -> None:
    index = pd.RangeIndex(5)
    single = pd.Series([0.0, np.nan, 0.8, 0.2, 0.1], index=index)
    double = pd.Series([0.0, np.nan, 0.1, 0.9, np.nan], index=index)
    triple = pd.Series([0.0, np.nan, 0.2, 0.3, 1.0], index=index)

    result = CandlestickFeatures._best_pattern_family(
        single,
        double,
        triple,
    )

    assert result.tolist() == [-1, -1, 0, 1, 2]
    assert result.dtype == "int8"


def test_default_candlestick_feature_surface_is_documented_and_unique() -> None:
    generator = CandlestickFeatures()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = generator.transform(_frame())

    generated = generator.generated_features
    assert len(generated) == 101
    assert len(set(generated)) == 101
    assert result.columns.is_unique
    assert generator.feature_names == generated
