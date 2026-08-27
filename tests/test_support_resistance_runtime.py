"""Runtime contracts for the current support/resistance generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.constants import CLOSE, HIGH, LOW, OPEN, VOLUME
from src.features.base import BaseFeatureGenerator, FeatureContext, FeatureMetadata
from src.features.pipeline import FeaturePipeline
from src.features.support_resistance import (
    SupportResistanceConfig,
    SupportResistanceFeatures,
)


class _VolumeDependencyStage(BaseFeatureGenerator):
    """Minimal dependency stage; volume calculations are tested separately."""

    def __init__(self) -> None:
        super().__init__(
            FeatureMetadata(
                name="VolumeFeatures",
                category="volume",
                feature_prefix="TestVolume",
            )
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        source_columns = tuple(df.columns)
        data = self.prepare_frame(df, context)
        self._add_feature(
            data,
            "DependencyReady",
            pd.Series(1.0, index=data.index),
        )
        return self.finalize_frame(data, source_columns)


def _market_frame(rows: int = 180) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, name="Date")
    offset = np.arange(rows, dtype=np.float64)
    close = pd.Series(
        100.0 + 0.04 * offset + 3.0 * np.sin(offset / 9.0),
        index=index,
    )
    volume = pd.Series(
        1_000_000.0 + 1_000.0 * offset + 100_000.0 * np.sin(offset / 7.0),
        index=index,
    )
    return pd.DataFrame(
        {
            OPEN: close - 0.3,
            HIGH: close + 1.2,
            LOW: close - 1.1,
            CLOSE: close,
            VOLUME: volume,
            "VOL_RelativeVolume20": volume / volume.rolling(20).mean(),
        },
        index=index,
    )


def test_nearest_level_distance_is_elementwise_and_bounded() -> None:
    frame = _market_frame()
    result = SupportResistanceFeatures().transform(frame)
    generated = [column for column in result if column not in frame]

    assert len(generated) == 115
    assert len(set(generated)) == len(generated)
    assert result.columns.is_unique

    for window in (10, 20, 50):
        feature = result[f"SR_NearestLevelDistance{window}"]
        assert feature.dropna().between(0.0, 1.0).all()


def test_pipeline_honors_custom_windows_prefix_and_unique_names() -> None:
    config = SupportResistanceConfig(
        sr_windows=(7, 14),
        atr_windows=(7, 14),
        feature_prefix="CustomSR",
        require_volume_confirmation=False,
    )
    result = FeaturePipeline().add_stage(
        SupportResistanceFeatures(config)
    ).fit_transform(_market_frame())

    assert len(result.feature_columns) == 79
    assert len(set(result.feature_columns)) == len(result.feature_columns)
    assert result.dataframe.columns.is_unique
    assert "CustomSR_NearestLevelDistance7" in result.feature_columns
    assert "CustomSR_CompositeScore" in result.feature_columns
    assert all(column.startswith("CustomSR_") for column in result.feature_columns)


def test_config_requires_atr_for_every_structural_horizon() -> None:
    with pytest.raises(ValueError, match="missing \[20\]"):
        SupportResistanceConfig(sr_windows=(10, 20), atr_windows=(10,))


def test_volume_confirmation_feature_must_be_numeric() -> None:
    frame = _market_frame()
    frame["VOL_RelativeVolume20"] = "invalid"

    with pytest.raises(TypeError, match="must be numeric"):
        SupportResistanceFeatures().transform(frame)


def test_volume_confirmation_controls_complete_breakout_episode() -> None:
    index = pd.date_range("2024-01-01", periods=12, name="Date")
    close = pd.Series(
        [10.0, 10.0, 10.0, 10.0, 10.0, 15.0, 17.0, 19.0, 10.0, 25.0, 27.0, 29.0],
        index=index,
    )
    frame = pd.DataFrame(
        {
            OPEN: close,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            "VOL_RelativeVolume20": 0.5,
        },
        index=index,
    )
    config = SupportResistanceConfig(
        sr_windows=(3,),
        atr_windows=(3,),
        breakout_atr_multiplier=0.0,
        breakout_volume_multiplier=1.2,
        require_volume_confirmation=True,
    )

    unconfirmed = SupportResistanceFeatures(config).transform(frame)
    confirmed_frame = frame.copy()
    confirmed_frame.loc[index[[5, 9]], "VOL_RelativeVolume20"] = 2.0
    confirmed = SupportResistanceFeatures(config).transform(confirmed_frame)

    breakout_columns = [
        "SR_BreakAboveResistance3",
        "SR_ResistanceBreakStrength3",
        "SR_BullBreakPersistence3",
        "SR_BreakoutQuality3",
        "SR_BreakoutPressure",
    ]
    assert unconfirmed.loc[index[5:7], breakout_columns].eq(0.0).all().all()
    assert confirmed.loc[index[5], breakout_columns].gt(0.0).all()

    # Confirmation is required only to initiate the episode.  Strength remains
    # active on the next low-volume candle while price remains above resistance.
    assert confirmed.loc[index[6], "SR_ResistanceBreakStrength3"] > 0.0

    # Re-entry resets the episode, so the later break needs fresh confirmation.
    assert confirmed.loc[index[8], "SR_ResistanceBreakStrength3"] == 0.0
    assert confirmed.loc[index[9], "SR_BreakAboveResistance3"] == 1


def test_rejection_window_controls_recent_level_defense_memory() -> None:
    index = pd.date_range("2024-01-01", periods=8, name="Date")
    frame = pd.DataFrame(
        {
            OPEN: [10.0, 10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 11.0],
            HIGH: [11.0, 11.0, 11.0, 12.0, 12.0, 12.0, 12.0, 12.0],
            LOW: [9.0, 9.0, 9.0, 9.0, 10.5, 10.5, 10.5, 10.5],
            CLOSE: [10.0, 10.0, 10.0, 12.0, 11.5, 11.5, 11.5, 11.5],
        },
        index=index,
    )
    common = {
        "sr_windows": (3,),
        "atr_windows": (3,),
        "require_volume_confirmation": False,
    }

    current_only = SupportResistanceFeatures(
        SupportResistanceConfig(**common, rejection_window=1)
    ).transform(frame)
    recent_memory = SupportResistanceFeatures(
        SupportResistanceConfig(**common, rejection_window=3)
    ).transform(frame)

    event_row = index[3]
    next_row = index[4]
    assert current_only.loc[event_row, "SR_SupportRejection3"] > 0.0
    assert recent_memory.loc[event_row, "SR_SupportRejection3"] == pytest.approx(
        current_only.loc[event_row, "SR_SupportRejection3"]
    )
    assert current_only.loc[next_row, "SR_SupportRejection3"] == 0.0
    assert recent_memory.loc[next_row, "SR_SupportRejection3"] > 0.0
    assert not current_only.equals(recent_memory)


def test_event_and_quality_features_preserve_structural_warmup_missingness() -> None:
    frame = _market_frame(rows=80)
    config = SupportResistanceConfig(
        sr_windows=(20,),
        atr_windows=(20,),
        require_volume_confirmation=False,
    )

    result = SupportResistanceFeatures(config).transform(frame)
    warmup_columns = [
        "SR_SupportTouch20",
        "SR_ResistanceTouch20",
        "SR_SupportTouchStrength20",
        "SR_SupportRejection20",
        "SR_BreakAboveResistance20",
        "SR_ResistanceBreakStrength20",
        "SR_BullBreakPersistence20",
        "SR_FailedBreakout20",
        "SR_BreakoutQuality20",
        "SR_BreakoutPressure",
    ]

    assert result.loc[:, warmup_columns].iloc[:20].isna().all().all()
    assert result.loc[:, warmup_columns].iloc[20:].notna().all().all()


def test_break_persistence_uses_only_observable_states_in_its_denominator() -> None:
    state = pd.Series([np.nan, np.nan, 1.0, 1.0, 0.0, 1.0])

    result = SupportResistanceFeatures._rolling_state_persistence(state, window=5)

    expected = pd.Series([np.nan, np.nan, 1.0, 1.0, 2.0 / 3.0, 0.75])
    pd.testing.assert_series_equal(result, expected)


def test_volume_dependency_is_conditional_and_enforced_during_pipeline_setup() -> None:
    required = SupportResistanceFeatures(
        SupportResistanceConfig(require_volume_confirmation=True)
    )
    independent = SupportResistanceFeatures(
        SupportResistanceConfig(require_volume_confirmation=False)
    )

    assert required.dependencies == ("VolumeFeatures",)
    assert independent.dependencies == ()

    pipeline = FeaturePipeline()
    pipeline.add(required)
    with pytest.raises(Exception, match="VolumeFeatures"):
        pipeline.transform(_market_frame())


def test_pipeline_accepts_volume_dependency_in_required_order() -> None:
    frame = _market_frame()
    pipeline = FeaturePipeline()
    pipeline.add(_VolumeDependencyStage())
    pipeline.add(SupportResistanceFeatures())

    result = pipeline.transform(frame)

    assert "VOL_RelativeVolume20" in result.dataframe
    assert "SR_BreakoutPressure" in result.dataframe
    assert [stage.generator_name for stage in result.metadata["stage_results"]] == [
        "VolumeFeatures",
        "SupportResistanceFeatures",
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"float_dtype": "bad"},
        {"float_dtype": "float16"},
        {"strict_range_validation": 1},
        {"require_volume_confirmation": 1},
        {"int_dtype": "int8"},
    ],
)
def test_config_rejects_invalid_or_removed_common_fields(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        SupportResistanceConfig(**kwargs)


def test_configured_float_dtype_applies_to_every_generated_feature() -> None:
    frame = _market_frame(rows=80)
    generator = SupportResistanceFeatures(
        SupportResistanceConfig(
            sr_windows=(5,),
            atr_windows=(5,),
            require_volume_confirmation=False,
            float_dtype="float64",
        )
    )

    result = generator.transform(frame)

    assert generator.generated_features
    assert all(
        result[column].dtype == np.dtype("float64")
        for column in generator.generated_features
    )


def test_nominal_price_infrastructure_is_not_exposed_as_model_features() -> None:
    frame = _market_frame(rows=80)
    result = SupportResistanceFeatures(
        SupportResistanceConfig(
            sr_windows=(5, 10),
            atr_windows=(5, 10, 20),
            require_volume_confirmation=False,
        )
    ).transform(frame)

    internal_columns = {
        "SR_ATR5",
        "SR_ATR10",
        "SR_ATR20",
        "SR_Support5",
        "SR_Resistance5",
        "SR_SupportUpperBand5",
        "SR_ResistanceLowerBand5",
        "SR_Support10",
        "SR_Resistance10",
        "SR_SupportUpperBand10",
        "SR_ResistanceLowerBand10",
    }
    assert internal_columns.isdisjoint(result.columns)
    assert {
        "SR_DistanceToSupport5",
        "SR_RangeWidthATR10",
        "SR_SupportQuality10",
        "SR_CompositeScore",
    }.issubset(result.columns)


def test_range_position_preserves_documented_structural_anchors() -> None:
    raw_position = pd.Series([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan])

    result = SupportResistanceFeatures._normalize_range_position(raw_position)

    expected = pd.Series([-1.0, -1.0, 0.0, 1.0, 1.0, np.nan])
    pd.testing.assert_series_equal(result, expected)


def test_intelligence_waits_for_every_configured_structural_horizon() -> None:
    frame = _market_frame(rows=80)
    result = SupportResistanceFeatures(
        SupportResistanceConfig(
            sr_windows=(5, 10, 20),
            atr_windows=(5, 10, 20),
            require_volume_confirmation=False,
        )
    ).transform(frame)
    intelligence_columns = [
        "SR_StructuralBias",
        "SR_SupportDominance",
        "SR_BreakoutPressure",
        "SR_FailedBreakBias",
        "SR_StructureConfidence",
        "SR_EntrySetupScore",
        "SR_CompositeScore",
    ]

    assert result.loc[:, intelligence_columns].iloc[:20].isna().all().all()
    assert result.loc[:, intelligence_columns].iloc[21:].notna().all().all()


def test_single_horizon_has_defined_zero_dispersion_agreement() -> None:
    frame = _market_frame(rows=50)
    result = SupportResistanceFeatures(
        SupportResistanceConfig(
            sr_windows=(5,),
            atr_windows=(5,),
            require_volume_confirmation=False,
        )
    ).transform(frame)

    available = result["SR_StructureConfidence"].dropna()
    assert not available.empty
    assert available.between(0.0, 1.0).all()
