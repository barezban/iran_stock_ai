"""Integration tests for full-panel single-file cross-sectional generation."""

from __future__ import annotations
from types import SimpleNamespace
from src.utils.progress import ProgressStatus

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
from src.features import (
    CrossSectionalArtifactReader,
    CrossSectionalArtifactWriter,
    CrossSectionalArtifactWriterConfig,
    DiskBackedCrossSectionalCoordinator,
    DiskCrossSectionalConfig,
    FeatureDataReader,
    FeatureDataWriter,
    FeatureProjection,
    FeatureSet,
)
from src.features.cross_sectional import CrossSectionalConfig, CrossSectionalFeatures
from src.features.cross_sectional_pipeline import CrossSectionalFeaturePipeline
from src.preprocessing import ProcessedDataWriter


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


@pytest.mark.parametrize("version", ["2", "3"])
def test_disk_cross_sectional_phase_matches_unpartitioned_pipeline_and_keeps_lineage(
    tmp_path, version, monkeypatch,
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

    writer = CrossSectionalArtifactWriter(paths, config=CrossSectionalArtifactWriterConfig(
        format_version=version, row_group_size=5,
    ))
    if version == "3":
        pq = pytest.importorskip("pyarrow.parquet", exc_type=ImportError)

    events = []
    report = DiskBackedCrossSectionalCoordinator(
        CrossSectionalFeatures(_config()),
        paths=paths,
        progress=SimpleNamespace(report=events.append),
        config=DiskCrossSectionalConfig(),
        artifact_writer=writer,
    ).run(references)

    assert events[-1].status is ProgressStatus.COMPLETED
    assert events[-1].completed == events[-1].total == 1
    families = [e for e in events if e.operation and e.operation.startswith('generated group:')]
    assert len(families) == 7
    assert [e.completed for e in families] == list(range(1, 8))
    assert all(e.total == 7 and e.unit == 'feature groups' for e in families)
    assert any(e.operation == 'assembling and validating full market panel' for e in events)
    assert any(e.operation == 'publishing cross-sectional artifact' for e in events)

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
    ref = report.output_reference
    keys = [DATE_COLUMN, "Symbol"]
    features = [c.name for c in manifest.columns if c.role == "feature"]
    for cols in (None, (), tuple(reversed(features[:2]))):
        request = FeatureProjection(ref, columns=cols, date_start=dates[1],
                                    date_end=dates[3], symbols=("B", "C"))
        subset = actual.loc[actual.Date.between(dates[1], dates[3]) & actual.Symbol.isin(["B", "C"]),
                            keys + (features if cols is None else list(cols))]
        pd.testing.assert_frame_equal(artifact_reader.read_projected(request), subset.reset_index(drop=True))
    empty = artifact_reader.read_projected(FeatureProjection(ref, symbols=("absent",)))
    pd.testing.assert_frame_equal(empty, actual[keys + features].iloc[:0].reset_index(drop=True))
    for options in ({"columns": ("missing",)}, {"columns": ("x", "x")},
                    {"date_start": dates[1], "date_end": dates[0]}):
        with pytest.raises(ValueError):
            artifact_reader.read_projected(FeatureProjection(ref, **options))
    assert report.partitions == 1
    assert report.history_rows == 0
    assert len(manifest.partitions) == 1
    if version == "3":
        part = manifest.partitions[0]
        assert manifest.storage_format == "parquet" and part.relative_path == "cross_sectional.parquet"
        info = pq.ParquetFile(part.resolve(ref.resolve(paths.data_dir).parent)).metadata
        assert info.num_row_groups == (len(actual) + 4) // 5
        scans = []
        scan = artifact_reader._read_parquet_fragment

        def observe(fragment, columns, predicate):
            scans.append(([g.id for g in fragment.row_groups], tuple(columns)))
            return scan(fragment, columns, predicate)

        monkeypatch.setattr(artifact_reader, "_read_parquet_fragment", observe)
        day = dates[0]
        only_keys = artifact_reader.read_projected(
            FeatureProjection(ref, columns=(), date_start=day, date_end=day)
        )
        pd.testing.assert_frame_equal(only_keys, actual.loc[actual.Date == day, keys].reset_index(drop=True))
        assert scans == [([0], tuple(keys))]
        for i in range(info.num_row_groups):
            group = info.row_group(i)
            stats = group.column(actual.columns.get_loc("Date")).statistics
            dates_in_group = actual.Date.iloc[i * 5:i * 5 + group.num_rows]
            assert (stats.min, stats.max) == (dates_in_group.min(), dates_in_group.max())

        def interrupt(frame, path):
            path.write_bytes(b"incomplete")
            raise OSError("interrupted parquet write")

        monkeypatch.setattr(writer, "_write_parquet", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            writer.write(expected, source_references=references, date_column="Date",
                         symbol_column="Symbol", configuration_fingerprint="a" * 64,
                         code_version="interrupted")
        assert not list(writer.root.glob(".tmp-*"))
    else:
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

    from src.core import artifacts
    from src.core.exceptions import ArtifactContractError
    hashes = []
    original_hash = artifacts.sha256_file

    def traced_hash(path):
        hashes.append(path)
        return original_hash(path)

    monkeypatch.setattr(artifacts, "sha256_file", traced_hash)
    handle = artifact_reader.open_verified(ref)
    keys_only = handle.read(columns=())
    subset = handle.read(columns=(features[0],), symbols=("B",))
    assert keys_only.attrs["feature_projection"].reference == ref
    assert subset.attrs["feature_projection"].columns == (features[0],)
    manifest_path = ref.resolve(paths.data_dir)
    payload_path = manifest.partitions[0].resolve(manifest_path.parent)
    assert hashes == [manifest_path, payload_path]
    with payload_path.open("r+b") as stream:
        first = stream.read(1)[0]
        stream.seek(0)
        stream.write(bytes([first ^ 255]))
    with pytest.raises(ArtifactContractError, match="changed"):
        handle.read(columns=())
    with pytest.raises(ArtifactContractError, match="checksum"):
        artifact_reader.open_verified(ref)

@pytest.mark.parametrize('error,status', [(OSError('disk full'),ProgressStatus.FAILED),
                                        (KeyboardInterrupt(),ProgressStatus.CANCELLED)])
def test_cross_sectional_publication_failure_progress(tmp_path, monkeypatch, error, status):
    paths = Paths(project_root=tmp_path)
    dates = pd.date_range('2025-01-01', periods=8, freq='D')
    references = tuple(_persist_symbol(paths, symbol, dates, float(i))
                       for i, symbol in enumerate(('A','B','C')))
    events = []
    coordinator = DiskBackedCrossSectionalCoordinator(CrossSectionalFeatures(_config()),
        paths=paths, progress=SimpleNamespace(report=events.append))
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(coordinator.artifact_writer, 'write', fail)
    with pytest.raises(type(error)) as caught:
        coordinator.run(references)
    assert caught.value is error
    assert events[-1].status is status
    assert events[-1].completed == 0
    assert not any(e.task_id == 'publication' and e.status is ProgressStatus.COMPLETED for e in events)


def test_full_panel_execution_needs_no_partition_overlap_history() -> None:
    generator = CrossSectionalFeatures()

    assert (
        DiskBackedCrossSectionalCoordinator._required_history_rows(generator)
        == 0
    )


def test_migration_preserves_legacy_and_verifies_before_activation(tmp_path):
    pytest.importorskip("pyarrow.parquet", exc_type=ImportError)
    from scripts.migrate_cross_sectional import migrate

    paths = Paths(project_root=tmp_path)
    dates = pd.date_range("2025-01-01", periods=4)
    inputs = [_persist_symbol(paths, name, dates, float(i)) for i, name in enumerate("ABC")]
    old = DiskBackedCrossSectionalCoordinator(
        CrossSectionalFeatures(_config()), paths=paths,
    ).run(inputs).output_reference
    reader = CrossSectionalArtifactReader(paths)
    new = migrate(paths)
    assert old == reader.latest() and new != old
    assert new.load(paths.data_dir).source_artifacts == old.load(paths.data_dir).source_artifacts
    assert migrate(paths, activate=True) == new == reader.latest()
    pd.testing.assert_frame_equal(reader.read(old).dataframe, reader.read(new).dataframe)


def test_cross_sectional_config_exposes_no_partition_limits() -> None:
    with pytest.raises(TypeError):
        DiskCrossSectionalConfig(dates_per_partition=2)  # type: ignore[call-arg]
