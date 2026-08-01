import logging

from logging.handlers import RotatingFileHandler

from datetime import datetime

from .paths import Paths


def setup_logger(name: str = "IranStockAI"):

    Paths.create_directories()

    logger = logging.getLogger(name)

    logger.setLevel(logging.INFO)

    logger.handlers.clear()

    formatter = logging.Formatter(

        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",

        datefmt="%Y-%m-%d %H:%M:%S"

    )

    logfile = Paths.LOG_DIR / (

        datetime.now().strftime("%Y%m%d") + ".log"

    )

    file_handler = RotatingFileHandler(

        logfile,

        maxBytes=10_000_000,

        backupCount=10,

        encoding="utf-8"

    )

    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()

    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)

    logger.addHandler(console_handler)

    logger.propagate = False

    return logger