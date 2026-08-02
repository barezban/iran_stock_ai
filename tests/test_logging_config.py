"""Tests for idempotent project logging configuration."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from config.logging_config import setup_logger
from config.paths import Paths


def _logger_name() -> str:
    return f"IranStockAI.test.{uuid4()}"


def _cleanup(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def test_repeated_setup_reuses_handlers(tmp_path) -> None:
    name = _logger_name()
    paths = Paths(project_root=tmp_path)
    logger = setup_logger(name=name, paths=paths)
    original_handlers = tuple(logger.handlers)

    try:
        configured_again = setup_logger(name=name, paths=paths)

        assert configured_again is logger
        assert tuple(logger.handlers) == original_handlers
        assert len(logger.handlers) == 2
    finally:
        _cleanup(logger)


def test_changed_path_replaces_and_closes_owned_handlers(tmp_path) -> None:
    name = _logger_name()
    first_paths = Paths(project_root=tmp_path / "first")
    second_paths = Paths(project_root=tmp_path / "second")
    logger = setup_logger(name=name, paths=first_paths)
    old_handlers = tuple(logger.handlers)

    try:
        setup_logger(name=name, paths=second_paths)

        assert len(logger.handlers) == 2
        assert not set(old_handlers).intersection(logger.handlers)
        file_handler = old_handlers[0]
        assert getattr(file_handler, "stream", None) is None
    finally:
        _cleanup(logger)


def test_external_handler_is_preserved(tmp_path) -> None:
    name = _logger_name()
    logger = logging.getLogger(name)
    external_handler = logging.NullHandler()
    logger.addHandler(external_handler)

    try:
        setup_logger(name=name, paths=Paths(project_root=tmp_path))
        setup_logger(
            name=name,
            paths=Paths(project_root=tmp_path),
            level=logging.DEBUG,
        )

        assert external_handler in logger.handlers
        assert len(logger.handlers) == 3
    finally:
        _cleanup(logger)


def test_concurrent_setup_does_not_duplicate_handlers(tmp_path) -> None:
    name = _logger_name()
    paths = Paths(project_root=tmp_path)

    with ThreadPoolExecutor(max_workers=8) as executor:
        loggers = list(
            executor.map(
                lambda _: setup_logger(name=name, paths=paths),
                range(32),
            )
        )

    logger = loggers[0]
    try:
        assert all(candidate is logger for candidate in loggers)
        assert len(logger.handlers) == 2
    finally:
        _cleanup(logger)
