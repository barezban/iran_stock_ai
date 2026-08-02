"""Central, idempotent logging configuration."""

from __future__ import annotations

import logging
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import RLock
from typing import Final

from .paths import DEFAULT_PATHS, Paths


LOGGER_NAME: Final = "IranStockAI"
LOG_FORMAT: Final = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT: Final = "%Y-%m-%d %H:%M:%S"
MAX_LOG_BYTES: Final = 10_000_000
LOG_BACKUP_COUNT: Final = 10
_OWNED_HANDLER_ATTRIBUTE: Final = "_iran_stock_ai_owned"
_CONFIG_KEY_ATTRIBUTE: Final = "_iran_stock_ai_config_key"
_SETUP_LOCK: Final = RLock()


def _configuration_key(logfile: Path, level: int) -> tuple[str, int]:
    return (str(logfile.resolve()), level)


def _owned_handlers(logger: logging.Logger) -> list[logging.Handler]:
    return [
        handler
        for handler in logger.handlers
        if getattr(handler, _OWNED_HANDLER_ATTRIBUTE, False)
    ]


def _mark_owned(handler: logging.Handler) -> None:
    setattr(handler, _OWNED_HANDLER_ATTRIBUTE, True)


def _remove_and_close_owned_handlers(logger: logging.Logger) -> None:
    """Remove project-owned handlers while preserving external integrations."""
    for handler in _owned_handlers(logger):
        logger.removeHandler(handler)
        handler.close()


def setup_logger(
    name: str = LOGGER_NAME,
    paths: Paths = DEFAULT_PATHS,
    level: int = logging.INFO,
) -> logging.Logger:
    """Return a configured logger without duplicating or leaking handlers.

    Calling this function repeatedly with the same logger name, log path, and
    level reuses the existing handlers. If those inputs change, only handlers
    created by this module are replaced and closed.
    """
    paths.create_directories()
    logfile = paths.log_dir / f"{datetime.now():%Y%m%d}.log"
    config_key = _configuration_key(logfile, level)
    logger = logging.getLogger(name)

    with _SETUP_LOCK:
        if (
            getattr(logger, _CONFIG_KEY_ATTRIBUTE, None) == config_key
            and len(_owned_handlers(logger)) == 2
        ):
            return logger

        _remove_and_close_owned_handlers(logger)

        formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
        file_handler = RotatingFileHandler(
            logfile,
            maxBytes=MAX_LOG_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        _mark_owned(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        _mark_owned(console_handler)

        logger.setLevel(level)
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        logger.propagate = False
        setattr(logger, _CONFIG_KEY_ATTRIBUTE, config_key)
    return logger
