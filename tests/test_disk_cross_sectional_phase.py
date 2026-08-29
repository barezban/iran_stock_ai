"""Integration tests for full-panel single-file cross-sectional generation."""

from __future__ import annotations

import pandas as pd
import pytest

from config.constants import (
    CLOSE,
    DATE_COLUMN,
    FINAL,
    HIGH,
    JALALI_DATE_COLUMN,
    LOW,
    OPEN,
    VALUE,
    VOLUME,
    WEEKDAY_COLUMN,
)
from config.paths import Paths
from src.core import StockData
from src.core.exceptions import ArtifactContractError
from src.features import (
    CrossSectionalArtifactReader,
    DiskBackedCrossSectionalCoordinator,
    DiskCrossSectionalConfig,
    FeatureDataReader,
    FeatureDataWriter,
    FeatureSet,
    SelectedFeatureArtifactWriter,
)
from src.features.cross_sectional import CrossSectionalConfig, CrossSectionalFeatures
from src.features.cross_sectional_pipeline import CrossSectionalFeaturePipeline
from src.features.feature_selector import (
    FeatureSelectionPipeline,
    FeatureSelectorConfig,
    SelectionFitContext,
)
from src.preprocessing import ProcessedDataWriter
from src.dataset_builder import (
    SelectedFeatureInputLoader,
    SelectedFeatureReadFilter,
    SelectedFeatureValueReader,
)


def _config() -> CrossSectionalConfig:
    return CrossSectionalConfig(
        minimum_symbols=3,
        minimum_sector_symbols=3,
        strict_source_columns=False,
        return_feature_columns=("MOM_Return",),
        momentum_feature_columns=("MOM_RSI5",),
        volume_feature_columns=(),
        liquidity_feature_columns=(),
        volatility_feature_columns=(),
        downside_risk_feature_columns=(),
        risk_adjusted_feature_columns=(),
        lower_is_better_risk_features=(),
        trend_feature_columns=(),
        moving_average_feature_columns=(),
        support_resistance_feature_columns=(),
        ichimoku_feature_columns=(),
        lower_is_better_technical_features=(),
        sector_return_feature_columns=(),
        sector_momentum_feature_columns=(),
        sector_technical_feature_columns=(),
        return_leadership_columns=("CS_MOM_Return_Rank",),
        momentum_leadership_columns=("CS_MOM_RSI5_Rank",),
        participation_quality_columns=(),
        relative_risk_columns=(),
        relative_technical_columns=(),
        sector_leadership_columns=(),
        intelligence_dimension_columns=(
            "CS_ReturnLeadershipScore",
            "CS_MomentumLeadershipScore",
        ),
        minimum_opportunity_dimensions=2,
        minimum_intelligence_dimensions=2,
        rank_momentum_windows=(1,),
        rank_stability_windows=(2,),
        relative_acceleration_windows=((1, 2),),
    )


def _persist_symbol(
    paths: Paths,
    symbol: str,
    dates: pd.DatetimeIndex,
    offset: float,
):
    close = pd.Series(range(len(dates)), dtype="float64") + 100.0 + offset
    source = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1403/10/{index + 1:02d}" for index in range(len(dates))],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: 1_000.0 + close,
            VOLUME: 100.0 + close,
            OPEN: close,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )
    stock = StockData(symbol, source)
    processed = ProcessedDataWriter(paths).write(
        stock,
        configuration_fingerprint="a" * 64,
        code_version="preprocessing-v1",
    ).reference
    frame = source.copy()
    frame["MOM_Return"] = pd.Series(range(len(frame)), dtype="float64") + offset
    frame["MOM_RSI5"] = pd.Series(range(len(frame)), dtype="float64") + 2.0 * offset
    feature_set = FeatureSet(
        frame,
        metadata={
            "source_columns": tuple(source.columns),
            "generator_order": ("FixtureMomentum",),
        },
    )
    feature_set.add_feature_group(
        "momentum",
        ["MOM_Return", "MOM_RSI5"],
        owner_name="FixtureMomentum",
    )
    return FeatureDataWriter(paths).write(
        symbol,
        feature_set,
        source_reference=processed,
        configuration_fingerprint="b" * 64,
        code_version="features-v1",
    ).reference


def test_disk_cross_sectional_phase_matches_unpartitioned_pipeline_and_keeps_lineage(
    tmp_path,
) -> None:
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    references = (
        _persist_symbol(paths, "A", dates, 0.0),
        _persist_symbol(paths, "B", dates.delete(2), 1.0),
        _persist_symbol(paths, "C", dates, 2.0),
    )
    reader = FeatureDataReader(paths)
    universe = {
        reference.name: reader.read(reference).feature_set
        for reference in references
    }
    expected = CrossSectionalFeaturePipeline(
        CrossSectionalFeatures(_config()), paths=paths
    ).transform(universe)

    report = DiskBackedCrossSectionalCoordinator(
        CrossSectionalFeatures(_config()),
        paths=paths,
        config=DiskCrossSectionalConfig(),
    ).run(references)

    artifact_reader = CrossSectionalArtifactReader(paths)
    partitions = tuple(artifact_reader.iter_partitions(report.output_reference))
    actual = pd.concat(
        [value.dataframe for value in partitions], ignore_index=True
    ).sort_values([DATE_COLUMN, "Symbol"], kind="stable").reset_index(drop=True)
    expected_frame = expected.dataframe.sort_values(
        [DATE_COLUMN, "Symbol"], kind="stable"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(actual, expected_frame)
    manifest = partitions[0].manifest
    assert report.partitions == 1
    assert report.history_rows == 0
    assert len(manifest.partitions) == 1
    assert manifest.partitions[0].relative_path == "cross_sectional.joblib"
    assert manifest.partition_by == ()
    assert manifest.attributes["storage_layout"] == "single_file"
    assert manifest.source_artifacts == tuple(sorted(references, key=lambda x: x.name))
    assert manifest.attributes["source_artifact_count"] == 3
    assert all(
        "features/cross_sectional" in value.reference.manifest_path
        for value in partitions
    )
    assert artifact_reader.latest() == report.output_reference

    training_features = expected_frame.loc[:, ["MOM_Return", "MOM_RSI5"]]
    selector = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(verbose=False)
    ).fit(
        training_features,
        fit_context=SelectionFitContext(fold_id="h5-fold0"),
    )
    selection = SelectedFeatureArtifactWriter(paths).write_pipeline(
        selector,
        source_references=(report.output_reference,),
        selection_name="stage_a_h5_fold0",
        code_version="selection-v1",
    )
    selected_input = SelectedFeatureInputLoader(paths).load(
        selection.schema.reference
    )

    assert "features/selected_features" in selection.schema.reference.manifest_path
    assert selection.manifest.source_artifacts == (report.output_reference,)
    assert selected_input.selection.selected_features == tuple(
        selector.get_result().selected_features
    )
    for feature_set in selected_input.features.values():
        assert tuple(feature_set.feature_columns) == selection.schema.selected_features
        assert tuple(feature_set.dataframe.columns) == (
            DATE_COLUMN,
            "Symbol",
            *selection.schema.selected_features,
        )

    filtered_parts = tuple(
        SelectedFeatureValueReader(paths).iter_partitions(
            selection.schema.reference,
            filter=SelectedFeatureReadFilter(
                symbols=("B",),
                date_start="2025-01-04",
                date_end="2025-01-06",
            ),
        )
    )
    assert filtered_parts
    for part in filtered_parts:
        assert part.dataframe["Symbol"].eq("B").all()
        assert part.dataframe[DATE_COLUMN].between(
            pd.Timestamp("2025-01-04"), pd.Timestamp("2025-01-06")
        ).all()
        assert tuple(part.dataframe.columns) == (
            DATE_COLUMN,
            "Symbol",
            *selection.schema.selected_features,
        )


def test_full_panel_execution_needs_no_partition_overlap_history() -> None:
    generator = CrossSectionalFeatures()

    assert (
        DiskBackedCrossSectionalCoordinator._required_history_rows(generator)
        == 0
    )


def test_cross_sectional_config_exposes_no_partition_limits() -> None:
    with pytest.raises(TypeError):
        DiskCrossSectionalConfig(dates_per_partition=2)  # type: ignore[call-arg]
