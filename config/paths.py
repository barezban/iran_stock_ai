"""Validated and overridable filesystem paths for the project."""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Mapping


ENV_PREFIX = "IRAN_STOCK_AI_"
DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _absolute(path: str | PathLike[str] | Path) -> Path:
    """Return a normalized absolute path without requiring it to exist."""
    return Path(path).expanduser().resolve()


@dataclass(frozen=True, slots=True)
class Paths:
    """Filesystem locations used by the application.

    A custom project root changes all derived paths. Individual writable
    locations can also be overridden, which is useful in production and tests.
    """

    project_root: Path = DEFAULT_PROJECT_ROOT
    data_dir: Path | None = None
    raw_data_dir: Path | None = None
    processed_data_dir: Path | None = None
    feature_data_dir: Path | None = None
    target_data_dir: Path | None = None
    dataset_data_dir: Path | None = None
    model_data_dir: Path | None = None
    prediction_data_dir: Path | None = None
    evaluation_data_dir: Path | None = None
    backtest_data_dir: Path | None = None
    cache_data_dir: Path | None = None
    log_dir: Path | None = None
    notebook_dir: Path | None = None
    test_dir: Path | None = None
    script_dir: Path | None = None
    _runtime_directories: tuple[Path, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        root = _absolute(self.project_root)
        data = _absolute(self.data_dir or root / "data")
        values = {
            "project_root": root,
            "data_dir": data,
            "raw_data_dir": _absolute(self.raw_data_dir or data / "raw"),
            "processed_data_dir": _absolute(
                self.processed_data_dir or data / "processed"
            ),
            "feature_data_dir": _absolute(self.feature_data_dir or data / "features"),
            "target_data_dir": _absolute(self.target_data_dir or data / "targets"),
            "dataset_data_dir": _absolute(self.dataset_data_dir or data / "datasets"),
            "model_data_dir": _absolute(self.model_data_dir or data / "models"),
            "prediction_data_dir": _absolute(
                self.prediction_data_dir or data / "predictions"
            ),
            "evaluation_data_dir": _absolute(
                self.evaluation_data_dir or data / "evaluation"
            ),
            "backtest_data_dir": _absolute(
                self.backtest_data_dir or data / "backtests"
            ),
            "cache_data_dir": _absolute(self.cache_data_dir or data / "cache"),
            "log_dir": _absolute(self.log_dir or root / "logs"),
            "notebook_dir": _absolute(self.notebook_dir or root / "notebooks"),
            "test_dir": _absolute(self.test_dir or root / "tests"),
            "script_dir": _absolute(self.script_dir or root / "scripts"),
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)

        runtime = (
            values["raw_data_dir"],
            values["processed_data_dir"],
            values["feature_data_dir"],
            values["target_data_dir"],
            values["dataset_data_dir"],
            values["model_data_dir"],
            values["prediction_data_dir"],
            values["evaluation_data_dir"],
            values["backtest_data_dir"],
            values["cache_data_dir"],
            values["log_dir"],
        )
        object.__setattr__(self, "_runtime_directories", runtime)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Paths":
        """Build paths from ``IRAN_STOCK_AI_*`` environment variables."""
        if environ is None:
            from os import environ as os_environ

            environ = os_environ

        names = (
            "project_root",
            "data_dir",
            "raw_data_dir",
            "processed_data_dir",
            "feature_data_dir",
            "target_data_dir",
            "dataset_data_dir",
            "model_data_dir",
            "prediction_data_dir",
            "evaluation_data_dir",
            "backtest_data_dir",
            "cache_data_dir",
            "log_dir",
            "notebook_dir",
            "test_dir",
            "script_dir",
        )
        overrides = {
            name: environ[f"{ENV_PREFIX}{name.upper()}"]
            for name in names
            if environ.get(f"{ENV_PREFIX}{name.upper()}")
        }
        return cls(**overrides)

    def create_directories(self) -> None:
        """Create writable runtime directories only."""
        for directory in self._runtime_directories:
            directory.mkdir(parents=True, exist_ok=True)


DEFAULT_PATHS = Paths.from_env()
