"""Tests for validated application settings."""

from __future__ import annotations

import pytest

from config.paths import Paths
from config.settings import Settings


def test_defaults_cover_both_forecast_horizons() -> None:
    settings = Settings()

    assert settings.forecast_horizons == (5, 10)
    assert settings.forecast_horizon == 5


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"forecast_horizons": ()}, "forecast_horizons"),
        ({"forecast_horizons": (10, 5)}, "unique and increasing"),
        ({"buy_k": 11, "top_k": 10}, "buy_k"),
        ({"quantiles": (0.5, 1.0)}, "strictly between"),
        ({"quantiles": (0.9, 0.1)}, "unique and increasing"),
        ({"n_jobs": 0}, "n_jobs"),
        ({"train_years": 0}, "walk-forward"),
    ],
)
def test_invalid_settings_are_rejected(
    overrides: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        Settings(**overrides)


def test_settings_can_be_loaded_from_environment(tmp_path) -> None:
    settings = Settings.from_env(
        {
            "IRAN_STOCK_AI_FORECAST_HORIZONS": "3, 7,10",
            "IRAN_STOCK_AI_QUANTILES": "0.1,0.5,0.9",
            "IRAN_STOCK_AI_TOP_K": "20",
            "IRAN_STOCK_AI_BUY_K": "4",
            "IRAN_STOCK_AI_N_JOBS": "2",
            "IRAN_STOCK_AI_PROJECT_ROOT": str(tmp_path),
        }
    )

    assert settings.forecast_horizons == (3, 7, 10)
    assert settings.quantiles == (0.1, 0.5, 0.9)
    assert settings.top_k == 20
    assert settings.buy_k == 4
    assert settings.n_jobs == 2
    assert settings.paths.project_root == tmp_path.resolve()


def test_invalid_environment_value_has_context() -> None:
    with pytest.raises(ValueError, match="Invalid top_k"):
        Settings.from_env({"IRAN_STOCK_AI_TOP_K": "ten"})


def test_explicit_paths_can_be_injected(tmp_path) -> None:
    paths = Paths(project_root=tmp_path, cache_data_dir=tmp_path / "fast-cache")
    settings = Settings(paths=paths)

    assert settings.paths.cache_data_dir == (tmp_path / "fast-cache").resolve()
