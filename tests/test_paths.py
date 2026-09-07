"""Tests for project path derivation and overrides."""

from __future__ import annotations

from config.paths import Paths


def test_project_root_override_updates_derived_paths(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)

    assert paths.data_dir == (tmp_path / "data").resolve()
    assert paths.raw_data_dir == (tmp_path / "data" / "raw").resolve()
    assert paths.dataset_data_dir == (tmp_path / "data" / "datasets").resolve()
    assert paths.evaluation_data_dir == (tmp_path / "data" / "evaluation").resolve()
    assert paths.backtest_data_dir == (tmp_path / "data" / "backtests").resolve()
    assert paths.log_dir == (tmp_path / "logs").resolve()


def test_individual_environment_paths_override_derived_paths(tmp_path) -> None:
    external_cache = tmp_path / "external" / "cache"
    external_datasets = tmp_path / "external" / "datasets"
    external_evaluation = tmp_path / "external" / "evaluation"
    external_backtests = tmp_path / "external" / "backtests"
    paths = Paths.from_env(
        {
            "IRAN_STOCK_AI_PROJECT_ROOT": str(tmp_path / "project"),
            "IRAN_STOCK_AI_CACHE_DATA_DIR": str(external_cache),
            "IRAN_STOCK_AI_DATASET_DATA_DIR": str(external_datasets),
            "IRAN_STOCK_AI_EVALUATION_DATA_DIR": str(external_evaluation),
            "IRAN_STOCK_AI_BACKTEST_DATA_DIR": str(external_backtests),
        }
    )

    assert paths.cache_data_dir == external_cache.resolve()
    assert paths.dataset_data_dir == external_datasets.resolve()
    assert paths.evaluation_data_dir == external_evaluation.resolve()
    assert paths.backtest_data_dir == external_backtests.resolve()
    assert paths.raw_data_dir == (tmp_path / "project" / "data" / "raw").resolve()


def test_create_directories_creates_only_runtime_locations(tmp_path) -> None:
    paths = Paths(project_root=tmp_path)

    paths.create_directories()

    assert paths.raw_data_dir.is_dir()
    assert paths.dataset_data_dir.is_dir()
    assert paths.evaluation_data_dir.is_dir()
    assert paths.backtest_data_dir.is_dir()
    assert paths.cache_data_dir.is_dir()
    assert paths.log_dir.is_dir()
    assert not paths.notebook_dir.exists()
    assert not paths.test_dir.exists()
    assert not paths.script_dir.exists()


def test_daily_inference_profile_isolates_market_data_and_cache(tmp_path) -> None:
    offline = Paths(project_root=tmp_path)

    daily = offline.for_daily_inference({})

    daily_root = (tmp_path / "data" / "inference").resolve()
    assert daily.raw_data_dir == daily_root / "raw"
    assert daily.processed_data_dir == daily_root / "processed"
    assert daily.feature_data_dir == daily_root / "features"
    assert daily.cache_data_dir == daily_root / "cache"
    assert offline.raw_data_dir == (tmp_path / "data" / "raw").resolve()
    assert offline.processed_data_dir == (tmp_path / "data" / "processed").resolve()
    assert offline.feature_data_dir == (tmp_path / "data" / "features").resolve()
    assert offline.cache_data_dir == (tmp_path / "data" / "cache").resolve()


def test_daily_inference_profile_preserves_shared_artifact_roots(tmp_path) -> None:
    offline = Paths(
        project_root=tmp_path,
        model_data_dir=tmp_path / "shared-models",
        prediction_data_dir=tmp_path / "shared-predictions",
    )

    daily = offline.for_daily_inference({})

    for name in (
        "project_root",
        "data_dir",
        "target_data_dir",
        "dataset_data_dir",
        "model_data_dir",
        "prediction_data_dir",
        "evaluation_data_dir",
        "backtest_data_dir",
        "log_dir",
        "notebook_dir",
        "test_dir",
        "script_dir",
    ):
        assert getattr(daily, name) == getattr(offline, name)
    assert daily.for_daily_inference({}) == daily


def test_daily_inference_profile_creates_isolated_runtime_directories(
    tmp_path,
) -> None:
    daily = Paths(project_root=tmp_path).for_daily_inference({})

    daily.create_directories()

    assert daily.raw_data_dir.is_dir()
    assert daily.processed_data_dir.is_dir()
    assert daily.feature_data_dir.is_dir()
    assert daily.cache_data_dir.is_dir()
    assert not (tmp_path / "data" / "raw").exists()
    assert not (tmp_path / "data" / "processed").exists()
    assert not (tmp_path / "data" / "features").exists()
    assert not (tmp_path / "data" / "cache").exists()


def test_daily_inference_environment_overrides_only_isolated_paths(tmp_path) -> None:
    offline = Paths(
        project_root=tmp_path,
        raw_data_dir=tmp_path / "offline-raw",
        model_data_dir=tmp_path / "shared-models",
        prediction_data_dir=tmp_path / "shared-predictions",
    )
    overrides = {
        "IRAN_STOCK_AI_INFERENCE_RAW_DATA_DIR": str(tmp_path / "daily-raw"),
        "IRAN_STOCK_AI_INFERENCE_PROCESSED_DATA_DIR": str(
            tmp_path / "daily-processed"
        ),
        "IRAN_STOCK_AI_INFERENCE_FEATURE_DATA_DIR": str(
            tmp_path / "daily-features"
        ),
        "IRAN_STOCK_AI_INFERENCE_CACHE_DATA_DIR": str(tmp_path / "daily-cache"),
        "IRAN_STOCK_AI_RAW_DATA_DIR": str(tmp_path / "must-not-be-read"),
    }

    daily = offline.for_daily_inference(overrides)

    assert daily.raw_data_dir == (tmp_path / "daily-raw").resolve()
    assert daily.processed_data_dir == (tmp_path / "daily-processed").resolve()
    assert daily.feature_data_dir == (tmp_path / "daily-features").resolve()
    assert daily.cache_data_dir == (tmp_path / "daily-cache").resolve()
    assert daily.model_data_dir == offline.model_data_dir
    assert daily.prediction_data_dir == offline.prediction_data_dir
    assert offline.raw_data_dir == (tmp_path / "offline-raw").resolve()


def test_blank_daily_inference_environment_values_use_profile_defaults(
    tmp_path,
) -> None:
    daily = Paths(project_root=tmp_path).for_daily_inference(
        {
            "IRAN_STOCK_AI_INFERENCE_RAW_DATA_DIR": "",
            "IRAN_STOCK_AI_INFERENCE_FEATURE_DATA_DIR": "   ",
        }
    )

    root = (tmp_path / "data" / "inference").resolve()
    assert daily.raw_data_dir == root / "raw"
    assert daily.feature_data_dir == root / "features"
