from dataclasses import dataclass

from .constants import *  # noqa: F403

@dataclass(frozen=True)
class Settings:

    random_state: int = RANDOM_STATE

    forecast_horizon: int = FORECAST_HORIZON

    top_k: int = TOP_K

    buy_k: int = BUY_K

    train_years: int = TRAIN_YEARS

    validation_years: int = VALIDATION_YEARS

    test_years: int = TEST_YEARS

    quantiles: tuple = QUANTILES

    n_jobs: int = N_JOBS