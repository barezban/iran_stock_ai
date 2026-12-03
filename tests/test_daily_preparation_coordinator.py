"""Tests for isolated daily raw-to-feature preparation orchestration."""

from __future__ import annotations

from pathlib import Path
from functools import partial
from run_manifest_helpers import publish_test_artifact
from types import SimpleNamespace

import numpy as np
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
from config.settings import Settings
from src.core import StockData
from src.core.artifacts import ArtifactReference, ArtifactStage
from src.core.run_manifest import RunManifestStore
from src.execution import (
    DAILY_LIQUIDITY_FEATURE_COLUMNS,
    DAILY_PREPARATION_STAGE_ORDER,
    DailyPreparationCoordinator,
    DailyPreparationError,
)
from src.features import (
    BaseFeatureGenerator,
    CrossSectionalArtifactWriter,
    DiskBackedFeatureCoordinator,
    FeatureContext,
    FeatureDataReader,
    FeatureMetadata,
    FeatureSet,
)
from src.inference import DailyInferenceRequest
from src.loaders import (
    DirectoryLoadResult,
    StockDirectoryLoader,
    StockDirectoryLoaderConfig,
)
from src.preprocessing import ProcessedDataWriter


class _Dependency:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths


class _HistoryLoader:
    def __init__(self, stocks: dict[str, StockData]) -> None:
        self.stocks = stocks

    def load(self, source: Path) -> StockData:
        return self.stocks[source.stem]


class _PersistingPreprocessor:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.writer = ProcessedDataWriter(paths)

    def run(self, stocks):
        artifacts = {
            symbol: self.writer.write(
                stock,
                configuration_fingerprint="a" * 64,
                code_version="daily-isolation-test",
            ).reference
            for symbol, stock in stocks.items()
        }
        return SimpleNamespace(
            artifacts=artifacts,
            report=SimpleNamespace(
                success=True,
                failures=(),
                requested_symbols=tuple(artifacts),
                eligible_symbols=tuple(artifacts),
            ),
        )


class _RollingFeature(BaseFeatureGenerator):
    window = 5

    def __init__(self) -> None:
        super().__init__(
            FeatureMetadata(
                name="DailyIsolationRollingFeature",
                category="price_action",
                version="1",
            )
        )

    def transform(
        self,
        df: pd.DataFrame,
        context: FeatureContext | None = None,
    ) -> pd.DataFrame:
        source_columns = tuple(df.columns)
        result = self.prepare_frame(df, context)
        self._add_feature(
            result,
            "RollingClose5",
            result[CLOSE].rolling(self.window, min_periods=self.window).mean(),
        )
        return self.finalize_frame(result, source_columns)


class _CrossSectionalPublisher:
    def __init__(self, paths: Paths) -> None:
        self.paths = paths
        self.reader = FeatureDataReader(paths)
        self.writer = CrossSectionalArtifactWriter(paths)

    def run(self, references):
        ordered = tuple(sorted(references, key=lambda value: value.name))
        panels: list[pd.DataFrame] = []
        for reference in ordered:
            loaded = self.reader.read(reference)
            panel = loaded.feature_set.dataframe.loc[
                :, [DATE_COLUMN, "RollingClose5"]
            ].copy()
            panel.insert(1, "Symbol", reference.name)
            panels.append(panel)
        feature_set = FeatureSet(
            pd.concat(panels, ignore_index=True).sort_values(
                [DATE_COLUMN, "Symbol"], kind="stable", ignore_index=True
            ),
            metadata={"source_columns": (DATE_COLUMN, "Symbol")},
        )
        feature_set.add_feature_group(
            "price_action",
            ["RollingClose5"],
            owner_name="DailyIsolationRollingFeature",
        )
        written = self.writer.write(
            feature_set,
            source_references=ordered,
            configuration_fingerprint="b" * 64,
            code_version="daily-isolation-test",
            date_column=DATE_COLUMN,
            symbol_column="Symbol",
        )
        return SimpleNamespace(
            input_artifact_ids=tuple(value.artifact_id for value in ordered),
            output_reference=written.reference,
        )


def _history_stock(symbol: str, offset: float) -> StockData:
    dates = pd.date_range("2026-08-24", periods=8, freq="D")
    close = pd.Series(np.arange(8, dtype=float) + 100.0 + offset)
    frame = pd.DataFrame(
        {
            DATE_COLUMN: dates,
            JALALI_DATE_COLUMN: [f"1405/06/{index + 2:02d}" for index in range(8)],
            WEEKDAY_COLUMN: dates.day_name(),
            VALUE: close * 1_000.0,
            VOLUME: close * 100.0,
            OPEN: close - 0.5,
            HIGH: close + 1.0,
            LOW: close - 1.0,
            CLOSE: close,
            FINAL: close,
        }
    )
    return StockData(symbol, frame)


def _file_snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _coordinator(
    tmp_path: Path,
    *,
    feature_failure: bool = False,
) -> tuple[DailyPreparationCoordinator, list[object], ArtifactReference]:
    base_paths = Paths(project_root=tmp_path)
    daily_paths = base_paths.for_daily_inference({})
    _reference = partial(publish_test_artifact, Path(base_paths.data_dir), prefix="inference")
    settings = Settings(paths=base_paths, n_jobs=1)
    calls: list[object] = []
    processed = _reference(ArtifactStage.PROCESSED, "A", "1")
    feature = _reference(
        ArtifactStage.FEATURES,
        "A",
        "2",
        source_artifacts=(processed,),
    )
    cross_sectional_reference = _reference(
        ArtifactStage.FEATURES,
        "market_cross_sectional",
        "3",
    )

    loader = _Dependency(daily_paths)

    def load_with_report(source=None):
        calls.append(("ingestion", source))
        return DirectoryLoadResult(
            stocks={"A": object()},
            report=SimpleNamespace(failures=(), loaded_symbols=("A",)),
        )

    loader.load_with_report = load_with_report
    preprocessing = _Dependency(daily_paths)

    def preprocess(stocks):
        calls.append(("preprocessing", tuple(stocks)))
        return SimpleNamespace(
            artifacts={"A": processed},
            report=SimpleNamespace(
                success=True,
                failures=(),
                requested_symbols=("A",),
                eligible_symbols=("A",),
            ),
        )

    preprocessing.run = preprocess
    feature_generation = _Dependency(daily_paths)

    def generate_features(references):
        calls.append(("per_symbol_features", tuple(references)))
        return SimpleNamespace(
            artifacts={} if feature_failure else {"A": feature},
            report=SimpleNamespace(
                success=not feature_failure,
                failures=(SimpleNamespace(message="failed"),)
                if feature_failure
                else (),
            ),
        )

    feature_generation.run = generate_features
    cross_sectional = _Dependency(daily_paths)

    def generate_cross_sectional(references):
        calls.append(("cross_sectional_features", tuple(references)))
        return SimpleNamespace(
            input_artifact_ids=(feature.artifact_id,),
            output_reference=cross_sectional_reference,
        )

    cross_sectional.run = generate_cross_sectional
    coordinator = DailyPreparationCoordinator(
        paths=base_paths,
        daily_paths=daily_paths,
        settings=settings,
        loader=loader,  # type: ignore[arg-type]
        preprocessing=preprocessing,  # type: ignore[arg-type]
        feature_generation=feature_generation,  # type: ignore[arg-type]
        cross_sectional=cross_sectional,  # type: ignore[arg-type]
    )
    return coordinator, calls, cross_sectional_reference


def test_daily_preparation_executes_exact_four_stage_graph(tmp_path) -> None:
    coordinator, calls, cross_sectional_reference = _coordinator(tmp_path)
    raw_source = tmp_path / "incoming"

    result = coordinator.run(raw_source)

    assert tuple(value.name for value in result.report.stages) == (
        DAILY_PREPARATION_STAGE_ORDER
    )
    assert [value[0] for value in calls] == list(DAILY_PREPARATION_STAGE_ORDER)
    assert calls[0] == ("ingestion", raw_source)
    assert result.cross_sectional_reference == cross_sectional_reference
    inference_request = DailyInferenceRequest(
        feature_reference=result.cross_sectional_reference
    )
    assert inference_request.feature_reference == result.cross_sectional_reference
    assert tuple(result.processed_artifacts) == ("A",)
    assert tuple(result.per_symbol_feature_artifacts) == ("A",)
    assert coordinator.last_result is result
    assert coordinator.paths.raw_data_dir == tmp_path / "data/inference/raw"
    assert coordinator.paths.model_data_dir == coordinator.base_paths.model_data_dir


def test_daily_preparation_supports_explicit_preprocessing_handoff(tmp_path) -> None:
    coordinator, calls, cross_sectional_reference = _coordinator(tmp_path)
    raw_source = tmp_path / "incoming"

    preprocessed = coordinator.prepare_processed(raw_source)

    assert [value[0] for value in calls] == ["ingestion", "preprocessing"]
    assert tuple(stage.name for stage in preprocessed.stages) == (
        "ingestion",
        "preprocessing",
    )
    assert tuple(preprocessed.processed_artifacts) == ("A",)
    assert coordinator.last_result is None

    result = coordinator.generate_features(preprocessed)

    assert [value[0] for value in calls] == list(DAILY_PREPARATION_STAGE_ORDER)
    assert result.cross_sectional_reference == cross_sectional_reference
    assert result.processed_artifacts == preprocessed.processed_artifacts
    assert coordinator.last_result is result


def test_daily_preparation_honors_loader_skip_policy_and_preserves_failures(
    tmp_path,
) -> None:
    coordinator, calls, _cross_sectional_reference = _coordinator(tmp_path)
    failure = SimpleNamespace(
        source=tmp_path / "EMPTY.csv",
        symbol="EMPTY",
        error_type="DataValidationError",
        message="Stock data cannot be empty.",
    )
    coordinator.loader.config = SimpleNamespace(error_policy="skip")

    def load_with_report(source=None):
        calls.append(("ingestion", source))
        return DirectoryLoadResult(
            stocks={"A": object()},
            report=SimpleNamespace(
                failures=(failure,),
                loaded_symbols=("A",),
            ),
        )

    coordinator.loader.load_with_report = load_with_report

    result = coordinator.prepare_processed()

    assert result.ingestion.failures == (failure,)
    assert tuple(result.processed_artifacts) == ("A",)
    assert [value[0] for value in calls] == ["ingestion", "preprocessing"]


def test_daily_preparation_remains_fail_closed_without_loader_skip_policy(
    tmp_path,
) -> None:
    coordinator, calls, _cross_sectional_reference = _coordinator(tmp_path)
    failure = SimpleNamespace(message="Stock data cannot be empty.")

    def load_with_report(source=None):
        calls.append(("ingestion", source))
        return DirectoryLoadResult(
            stocks={"A": object()},
            report=SimpleNamespace(failures=(failure,), loaded_symbols=("A",)),
        )

    coordinator.loader.load_with_report = load_with_report

    with pytest.raises(DailyPreparationError, match="Ingestion reported 1"):
        coordinator.prepare_processed()

    assert [value[0] for value in calls] == ["ingestion"]


def test_daily_preparation_supports_explicit_per_symbol_handoff(tmp_path) -> None:
    coordinator, calls, cross_sectional_reference = _coordinator(tmp_path)
    preprocessed = coordinator.prepare_processed()

    per_symbol = coordinator.generate_per_symbol_features(preprocessed)

    assert [value[0] for value in calls] == [
        "ingestion",
        "preprocessing",
        "per_symbol_features",
    ]
    assert tuple(stage.name for stage in per_symbol.stages) == (
        "ingestion",
        "preprocessing",
        "per_symbol_features",
    )
    assert tuple(per_symbol.per_symbol_feature_artifacts) == ("A",)
    assert coordinator.last_result is None

    result = coordinator.generate_cross_sectional_features(per_symbol)

    assert [value[0] for value in calls] == list(DAILY_PREPARATION_STAGE_ORDER)
    assert result.cross_sectional_reference == cross_sectional_reference
    assert result.per_symbol_feature_artifacts == (
        per_symbol.per_symbol_feature_artifacts
    )
    assert coordinator.last_result is result


def test_daily_preparation_resumes_from_persisted_per_symbol_collection(tmp_path) -> None:
    coordinator, calls, cross_sectional_reference = _coordinator(tmp_path)
    processed = coordinator.preprocessing.run({"A": object()}).artifacts["A"]
    feature = coordinator.feature_generation.run((processed,)).artifacts["A"]
    calls.clear()
    run_reference = RunManifestStore(
        coordinator.paths.data_dir,
        coordinator.paths.feature_data_dir / "runs",
    ).publish_collection(
        "per_symbol_features",
        {"A": feature},
        expected_symbols=("A",),
        stage=ArtifactStage.FEATURES,
        configuration_fingerprint="a" * 64,
        code_version="test-v1",
        sources={"A": processed},
    )

    result = coordinator.generate_cross_sectional_from_collection(run_reference)

    assert [value[0] for value in calls] == ["cross_sectional_features"]
    assert result.per_symbol_run_reference == run_reference
    assert result.processed_artifacts == {"A": processed}
    assert result.per_symbol_feature_artifacts == {"A": feature}
    assert result.cross_sectional_reference == cross_sectional_reference
    assert result.run_reference is not None
    manifest = coordinator.run_store.read(result.run_reference)
    assert manifest.details["per_symbol_run_id"] == run_reference.run_id
    assert manifest.details["resume_mode"] == "persisted_per_symbol_collection"


def test_daily_preparation_run_identity_is_artifact_deterministic(tmp_path) -> None:
    coordinator, _calls, _cross_sectional_reference = _coordinator(tmp_path)

    first = coordinator.run()
    second = coordinator.run()

    assert first.run_id == second.run_id


def test_daily_preparation_fails_fast_with_stage_history(tmp_path) -> None:
    coordinator, calls, _cross_sectional_reference = _coordinator(
        tmp_path,
        feature_failure=True,
    )

    with pytest.raises(DailyPreparationError) as captured:
        coordinator.run()

    assert captured.value.stage == "per_symbol_features"
    assert tuple(value.name for value in captured.value.completed_stages) == (
        "ingestion",
        "preprocessing",
    )
    assert [value[0] for value in calls] == [
        "ingestion",
        "preprocessing",
        "per_symbol_features",
    ]
    assert coordinator.last_result is None


def test_daily_preparation_rejects_offline_dependency_paths(tmp_path) -> None:
    base_paths = Paths(project_root=tmp_path)
    daily_paths = base_paths.for_daily_inference({})
    offline_loader = _Dependency(base_paths)
    offline_loader.load_with_report = lambda _source=None: None

    with pytest.raises(ValueError, match="daily path profile"):
        DailyPreparationCoordinator(
            paths=base_paths,
            daily_paths=daily_paths,
            settings=Settings(paths=base_paths),
            loader=offline_loader,  # type: ignore[arg-type]
            preprocessing=_Dependency(daily_paths),  # type: ignore[arg-type]
            feature_generation=_Dependency(daily_paths),  # type: ignore[arg-type]
            cross_sectional=_Dependency(daily_paths),  # type: ignore[arg-type]
        )


def test_daily_preparation_requires_explicit_feature_factories(tmp_path) -> None:
    base_paths = Paths(project_root=tmp_path)

    with pytest.raises(ValueError, match="generator_factories are required"):
        DailyPreparationCoordinator(
            paths=base_paths,
            daily_paths=base_paths.for_daily_inference({}),
            settings=Settings(paths=base_paths),
        )


def test_daily_default_cross_sectional_liquidity_uses_available_ohlcv_proxy(
    tmp_path,
) -> None:
    base_paths = Paths(project_root=tmp_path)
    coordinator = DailyPreparationCoordinator(
        generator_factories=(_RollingFeature,),
        paths=base_paths,
        daily_paths=base_paths.for_daily_inference({}),
        settings=Settings(paths=base_paths, n_jobs=1),
    )

    assert coordinator.cross_sectional.generator.config.liquidity_feature_columns == (
        DAILY_LIQUIDITY_FEATURE_COLUMNS
    )


def test_daily_preparation_isolates_writes_and_preserves_rolling_history(
    tmp_path,
) -> None:
    offline = Paths(project_root=tmp_path)
    daily = offline.for_daily_inference({})
    sentinel_paths = (
        Path(offline.raw_data_dir) / "LATEST.json",
        Path(offline.processed_data_dir) / "symbols/offline/LATEST.json",
        Path(offline.feature_data_dir) / "symbols/offline/LATEST.json",
        Path(offline.feature_data_dir) / "cross_sectional/LATEST.json",
    )
    for index, path in enumerate(sentinel_paths):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"offline-sentinel-{index}", encoding="utf-8")
    offline_before = {
        root: _file_snapshot(root)
        for root in (
            Path(offline.raw_data_dir),
            Path(offline.processed_data_dir),
            Path(offline.feature_data_dir),
        )
    }

    champion_path = Path(offline.model_data_dir) / "registry/CHAMPION.json"
    champion_path.parent.mkdir(parents=True, exist_ok=True)
    champion_path.write_text("shared-champion-sentinel", encoding="utf-8")

    Path(daily.raw_data_dir).mkdir(parents=True, exist_ok=True)
    stocks = {
        symbol: _history_stock(symbol, float(index))
        for index, symbol in enumerate(("AAA", "BBB", "CCC"))
    }
    for symbol in stocks:
        (Path(daily.raw_data_dir) / f"{symbol}.csv").write_text(
            "daily-source-placeholder",
            encoding="utf-8",
        )
    daily_raw_before = {
        path: path.read_bytes() for path in Path(daily.raw_data_dir).glob("*.csv")
    }
    loader = StockDirectoryLoader(
        daily,
        loader=_HistoryLoader(stocks),  # type: ignore[arg-type]
        config=StockDirectoryLoaderConfig(max_workers=1),
    )
    preprocessing = _PersistingPreprocessor(daily)
    feature_generation = DiskBackedFeatureCoordinator(
        (_RollingFeature,),
        paths=daily,
        settings=Settings(paths=daily, n_jobs=1),
    )
    cross_sectional = _CrossSectionalPublisher(daily)

    result = DailyPreparationCoordinator(
        paths=offline,
        daily_paths=daily,
        settings=Settings(paths=offline, n_jobs=1),
        loader=loader,
        preprocessing=preprocessing,  # type: ignore[arg-type]
        feature_generation=feature_generation,
        cross_sectional=cross_sectional,  # type: ignore[arg-type]
    ).run()

    assert {
        path: path.read_bytes() for path in Path(daily.raw_data_dir).glob("*.csv")
    } == daily_raw_before
    assert {
        root: _file_snapshot(root)
        for root in (
            Path(offline.raw_data_dir),
            Path(offline.processed_data_dir),
            Path(offline.feature_data_dir),
        )
    } == offline_before
    assert all(
        reference.manifest_path.startswith("inference/processed/")
        for reference in result.processed_artifacts.values()
    )
    assert all(
        reference.manifest_path.startswith("inference/features/")
        for reference in result.per_symbol_feature_artifacts.values()
    )
    assert result.cross_sectional_reference.manifest_path.startswith(
        "inference/features/"
    )
    assert daily.model_data_dir == offline.model_data_dir
    assert daily.prediction_data_dir == offline.prediction_data_dir
    assert champion_path.read_text(encoding="utf-8") == "shared-champion-sentinel"

    loaded = FeatureDataReader(daily).read(
        result.per_symbol_feature_artifacts["AAA"]
    )
    rolling = loaded.feature_set.dataframe["RollingClose5"]
    assert len(rolling) == 8
    assert rolling.iloc[:4].isna().all()
    assert rolling.iloc[-1] == pytest.approx(
        stocks["AAA"].data[CLOSE].iloc[-5:].mean()
    )


def test_daily_run_manifest_is_complete_and_uses_isolated_storage(tmp_path) -> None:
    coordinator, _, _ = _coordinator(tmp_path)
    result = coordinator.run()
    assert result.run_reference is not None
    assert result.run_reference.manifest_path.startswith("inference/features/runs/")
    manifest = coordinator.run_store.read(result.run_reference)
    assert manifest.expected_stages == DAILY_PREPARATION_STAGE_ORDER
    assert manifest.stages[-1].outputs["universe"].reference == result.cross_sectional_reference.to_dict()
    assert coordinator.run_store.latest("daily_preparation") == result.run_reference
    assert not (Path(coordinator.paths.data_dir) / "runs").exists()


def test_daily_failure_preserves_previous_complete_run(tmp_path) -> None:
    coordinator, _, _ = _coordinator(tmp_path)
    first = coordinator.run()

    def fail(*args):
        raise OSError("cross section failed")

    coordinator.cross_sectional.run = fail
    with pytest.raises(DailyPreparationError, match="cross_sectional_features"):
        coordinator.run()
    assert coordinator.last_result is None
    assert coordinator.run_store.latest("daily_preparation") == first.run_reference
