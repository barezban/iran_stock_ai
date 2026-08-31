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
