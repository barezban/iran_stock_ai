"""Tests for validated Date/Symbol/Horizon feature-target joining."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from config.constants import CLOSE, DATE_COLUMN, HIGH, LOW, OPEN
from src.core.exceptions import DataValidationError
from src.dataset_builder import (
    DatasetBuilderConfig,
    FeatureTargetJoiner,
    JoinedObservationTable,
    ObservationTableSchema,
)
from src.features.base import FeatureSet
from src.targets import TargetConfig, TargetGenerator, UniverseTargetAssembler


@pytest.mark.parametrize('task', ['regression', 'classification', 'ranking'])
def test_keys_first_sampling_matches_full_observation_sampling(task):
    from src.feature_selection.sampling import DeterministicTrainingSampler, SelectionSamplingConfig
    from src.targets import TargetNameSchema
    targets = _targets(TargetConfig(horizons=(2,)))
    features = {'A': _feature_set('A'), 'B': _feature_set('B')}
    joiner = FeatureTargetJoiner(DatasetBuilderConfig(horizons=(2,)))
    wide = joiner.join(features, targets).dataframe
    keys = wide[['Date','Symbol']].drop_duplicates().reset_index(drop=True)
    narrow = joiner.join_keys(keys, targets)
    pd.testing.assert_frame_equal(narrow, wide.drop(columns=['F1','F2']))
    names = TargetNameSchema(targets.config).for_horizon(2)
    target = {'regression':names.maximum_return, 'classification':names.return_at_least_threshold,
              'ranking':names.relevance_score}[task]
    cutoff = pd.Timestamp('2024-01-07')
    def mature(frame):
        return frame.loc[frame.LabelAvailable & (frame.LabelEndDate < cutoff)].reset_index(drop=True)
    sampler = DeterministicTrainingSampler(SelectionSamplingConfig(maximum_rows=4,time_bins=2))
    a = sampler.sample(mature(wide),task=task,date_column='Date',symbol_column='Symbol',target_column=target)
    b = sampler.sample(mature(narrow),task=task,date_column='Date',symbol_column='Symbol',target_column=target)
    assert a.sample_fingerprint == b.sample_fingerprint
    pd.testing.assert_frame_equal(a.frame.drop(columns=['F1','F2']), b.frame)


def test_keys_join_keeps_coverage_and_missing_policy_checks():
    targets = _targets(TargetConfig(horizons=(2,)))
    keys = targets.dataframe[['Date','Symbol']].copy()
    joiner = FeatureTargetJoiner(DatasetBuilderConfig(horizons=(2,)))
    with pytest.raises(DataValidationError, match='coverage'):
        joiner.join_keys(keys.iloc[1:], targets)
    with pytest.raises(DataValidationError, match='unique'):
        joiner.join_keys(pd.concat([keys, keys.iloc[:1]],ignore_index=True), targets)
    with pytest.raises(ValueError, match='missing-feature'):
        FeatureTargetJoiner(DatasetBuilderConfig(horizons=(2,), drop_rows_with_missing_features=True)).join_keys(keys,targets)


def _price_frame(*, boosted: bool = False) -> pd.DataFrame:
    high = [92.0, 102.0, 110.0, 108.0, 112.0, 111.0, 113.0]
    if boosted:
        high = [92.0, 102.0, 130.0, 128.0, 132.0, 131.0, 133.0]
    return pd.DataFrame(
        {
            OPEN: [90.0, 100.0, 101.0, 105.0, 106.0, 108.0, 109.0],
            HIGH: high,
            LOW: [88.0, 98.0, 95.0, 97.0, 104.0, 105.0, 106.0],
            CLOSE: [91.0, 101.0, 106.0, 107.0, 110.0, 109.0, 112.0],
        },
        index=pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN),
    )


def _targets(config: TargetConfig):
    target_sets = {
        "A": TargetGenerator(config).generate(_price_frame(), symbol="A"),
        "B": TargetGenerator(config).generate(
            _price_frame(boosted=True),
            symbol="B",
        ),
    }
    return UniverseTargetAssembler(config).assemble(target_sets)


def _feature_set(
    symbol: str,
    *,
    date_index: bool = False,
    missing_first: bool = False,
) -> FeatureSet:
    dates = pd.date_range("2024-01-01", periods=7, freq="D", name=DATE_COLUMN)
    f1 = np.arange(7, dtype=float) + (10.0 if symbol == "B" else 0.0)
    if missing_first:
        f1[0] = np.nan
    frame = pd.DataFrame(
        {
            "F1": f1,
            "F2": np.linspace(0.0, 1.0, 7),
        },
        index=dates if date_index else pd.RangeIndex(7),
    )
    if not date_index:
        frame.insert(0, DATE_COLUMN, dates)
    feature_set = FeatureSet(frame, metadata={"symbol": symbol})
    feature_set.add_feature_group("test", ["F1", "F2"], owner_name="Fixture")
    return feature_set


def _features(**kwargs) -> dict[str, FeatureSet]:
    return {
        "A": _feature_set("A", **kwargs),
        "B": _feature_set("B", **kwargs),
    }


def _joiner(**overrides) -> FeatureTargetJoiner:
    return FeatureTargetJoiner(
        DatasetBuilderConfig(horizons=(2, 3), **overrides)
    )


def test_join_establishes_unique_canonical_observation_table() -> None:
    config = TargetConfig(horizons=(2, 3), relevance_grade_count=8)
    joiner = _joiner()

    result = joiner.join_with_report(_features(), _targets(config))
    observations = result.observations
    frame = observations.dataframe

    assert len(observations) == 28
    assert observations.feature_columns == ("F1", "F2")
    assert observations.horizons == (2, 3)
    assert observations.symbols == ("A", "B")
    assert not frame.duplicated(["Date", "Symbol", "Horizon"]).any()
    assert tuple(frame.columns) == observations.schema.columns
    assert tuple(frame.columns[:5]) == ("Date", "Symbol", "Horizon", "F1", "F2")
    assert result.report.feature_rows == 14
    assert result.report.target_rows == 28
    assert result.report.joined_rows == 28
    assert result.report.feature_count == 2
    assert result.report.unmatched_target_keys == 0
    assert result.report.unused_feature_keys == 0
    assert result.report.data_fingerprint == observations.data_fingerprint
    assert joiner.last_report == result.report


def test_join_preserves_label_audit_and_unavailable_tail_contract() -> None:
    config = TargetConfig(horizons=(2, 3))
    target_set = _targets(config)

    observations = _joiner().join(_features(), target_set)
    frame = observations.dataframe

    for name in ("EntryDate", "EntryPrice", "LabelEndDate", "LabelAvailable"):
        assert name in frame
    assert len(observations.available_frame()) == target_set.available_rows
    assert frame.loc[~frame["LabelAvailable"], "Target_RelevanceGrade"].isna().all()


def test_join_filters_to_configured_horizon_without_schema_drift() -> None:
    target_config = TargetConfig(horizons=(2, 3))
    joiner = FeatureTargetJoiner(DatasetBuilderConfig(horizons=(2,)))

    observations = joiner.join(_features(), _targets(target_config))

    assert observations.horizons == (2,)
    assert len(observations) == 14
    assert (observations.dataframe["Horizon"] == 2).all()


def test_explicit_feature_selection_uses_registered_features_only() -> None:
    target_config = TargetConfig(horizons=(2, 3))
    joiner = _joiner(feature_columns=("F2",))

    observations = joiner.join(_features(), _targets(target_config))

    assert observations.feature_columns == ("F2",)
    assert "F1" not in observations.dataframe

    with pytest.raises(DataValidationError, match="unregistered"):
        _joiner(feature_columns=("Missing",)).join(
            _features(),
            _targets(target_config),
        )


def test_datetime_index_feature_identity_is_supported() -> None:
    config = TargetConfig(horizons=(2, 3))

    observations = _joiner().join(
        _features(date_index=True),
        _targets(config),
    )

    assert len(observations) == 28
    assert pd.api.types.is_datetime64_any_dtype(observations.dataframe["Date"])


def test_join_accepts_canonical_market_wide_feature_set() -> None:
    config = TargetConfig(horizons=(2, 3))
    frames = []
    for symbol, feature_set in _features().items():
        frame = feature_set.dataframe.copy(deep=True)
        frame.insert(1, "Symbol", symbol)
        frames.append(frame)
    panel = FeatureSet(
        pd.concat(frames, ignore_index=True).sort_values(
            ["Date", "Symbol"], kind="stable", ignore_index=True
        )
    )
    panel.add_feature_group("test", ["F1", "F2"], owner_name="Fixture")

    observations = _joiner().join(panel, _targets(config))

    assert len(observations) == 28
    assert observations.feature_columns == ("F1", "F2")
    assert observations.symbols == ("A", "B")


def test_sources_are_not_mutated_by_joining() -> None:
    config = TargetConfig(horizons=(2, 3))
    features = _features()
    targets = _targets(config)
    expected_features = {
        symbol: feature_set.dataframe.copy(deep=True)
        for symbol, feature_set in features.items()
    }
    expected_targets = targets.dataframe.copy(deep=True)

    _joiner().join(features, targets)

    for symbol, feature_set in features.items():
        pdt.assert_frame_equal(feature_set.dataframe, expected_features[symbol])
    pdt.assert_frame_equal(targets.dataframe, expected_targets)


def test_strict_coverage_rejects_missing_or_unused_feature_keys() -> None:
    config = TargetConfig(horizons=(2, 3))
    missing = _features()
    missing["A"].dataframe = missing["A"].dataframe.iloc[1:].reset_index(drop=True)

    with pytest.raises(DataValidationError, match="coverage must match"):
        _joiner().join(missing, _targets(config))

    extra = _features()
    extra_row = extra["A"].dataframe.iloc[[-1]].copy()
    extra_row[DATE_COLUMN] = pd.Timestamp("2024-01-08")
    extra["A"].dataframe = pd.concat(
        [extra["A"].dataframe, extra_row],
        ignore_index=True,
    )
    with pytest.raises(DataValidationError, match="coverage must match"):
        _joiner().join(extra, _targets(config))


def test_relaxed_coverage_inner_joins_and_reports_missing_keys() -> None:
    config = TargetConfig(horizons=(2, 3))
    features = _features()
    features["A"].dataframe = features["A"].dataframe.iloc[1:].reset_index(drop=True)
    joiner = _joiner(require_complete_feature_coverage=False)

    result = joiner.join_with_report(features, _targets(config))

    assert len(result.observations) == 26
    assert result.report.unmatched_target_keys == 1
    assert result.report.unused_feature_keys == 0


def test_missing_feature_policy_preserves_or_drops_warmup_rows() -> None:
    config = TargetConfig(horizons=(2, 3))
    features = _features(missing_first=True)

    preserved = _joiner().join_with_report(features, _targets(config))
    dropped = _joiner(drop_rows_with_missing_features=True).join_with_report(
        features,
        _targets(config),
    )

    assert preserved.report.rows_with_missing_features == 4
    assert len(preserved.observations) == 28
    assert len(dropped.observations) == 24
    assert not dropped.observations.dataframe[["F1", "F2"]].isna().any().any()


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda feature_set: setattr(
                feature_set,
                "dataframe",
                feature_set.dataframe.assign(F1="bad"),
            ),
            "must be numeric",
        ),
        (
            lambda feature_set: setattr(
                feature_set,
                "dataframe",
                feature_set.dataframe.assign(
                    F1=[0.0, 1.0, np.inf, 3.0, 4.0, 5.0, 6.0]
                ),
            ),
            "infinity",
        ),
        (
            lambda feature_set: setattr(
                feature_set,
                "dataframe",
                feature_set.dataframe.assign(
                    **{DATE_COLUMN: feature_set.dataframe[DATE_COLUMN].astype(str)}
                ),
            ),
            "datetime dtype",
        ),
    ],
)
def test_invalid_feature_values_are_rejected(mutator, message) -> None:
    config = TargetConfig(horizons=(2, 3))
    features = _features()
    mutator(features["A"])

    with pytest.raises(DataValidationError, match=message):
        _joiner().join(features, _targets(config))


def test_feature_schema_and_symbol_identity_are_enforced() -> None:
    config = TargetConfig(horizons=(2, 3))
    inconsistent = _features()
    inconsistent["B"].feature_groups["test"] = ["F2", "F1"]
    with pytest.raises(DataValidationError, match="same ordered feature schema"):
        _joiner().join(inconsistent, _targets(config))

    wrong_symbol = _features()
    wrong_symbol["A"].metadata["symbol"] = "OTHER"
    with pytest.raises(DataValidationError, match="metadata symbol"):
        _joiner().join(wrong_symbol, _targets(config))

    missing_symbol = {"A": _feature_set("A")}
    with pytest.raises(DataValidationError, match="symbol universes"):
        _joiner().join(missing_symbol, _targets(config))


def test_observation_schema_rejects_feature_name_collisions() -> None:
    config = TargetConfig(horizons=(2,))

    with pytest.raises(ValueError, match="collide"):
        ObservationTableSchema(("LabelEndDate",), config)
    with pytest.raises(ValueError, match="collide"):
        ObservationTableSchema(("Target_MaxReturn",), config)


def test_joined_observation_contract_rejects_duplicate_identity() -> None:
    config = TargetConfig(horizons=(2, 3))
    valid = _joiner().join(_features(), _targets(config))
    duplicate = pd.concat(
        [valid.dataframe, valid.dataframe.iloc[[0]]],
        ignore_index=True,
    ).sort_values(["Date", "Symbol", "Horizon"], ignore_index=True)

    with pytest.raises(DataValidationError, match="unique by Date"):
        JoinedObservationTable(
            duplicate,
            valid.schema,
            valid.feature_fingerprint,
            valid.target_fingerprint,
        )


def test_horizon_accessor_returns_defensive_copy() -> None:
    config = TargetConfig(horizons=(2, 3))
    observations = _joiner().join(_features(), _targets(config))

    horizon = observations.for_horizon(2)
    horizon.loc[:, "F1"] = -999.0

    assert not (observations.dataframe.loc[observations.dataframe["Horizon"] == 2, "F1"] == -999.0).any()
    with pytest.raises(ValueError, match="absent"):
        observations.for_horizon(10)


def test_joiner_rejects_invalid_public_inputs() -> None:
    config = TargetConfig(horizons=(2, 3))

    with pytest.raises(TypeError, match="DatasetBuilderConfig"):
        FeatureTargetJoiner(object())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="UniverseTargetSet"):
        _joiner().join(_features(), pd.DataFrame())  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FeatureSet"):
        _joiner().join(
            {"A": pd.DataFrame(), "B": _feature_set("B")},  # type: ignore[dict-item]
            _targets(config),
        )
