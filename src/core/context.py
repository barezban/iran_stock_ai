from dataclasses import dataclass

from config.settings import Settings


@dataclass
class Context:
    """
    Runtime context shared across the pipeline.
    """

    settings: Settings

    current_date: str = ""

    fold: int = 0