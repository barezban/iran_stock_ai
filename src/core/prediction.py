from dataclasses import dataclass


@dataclass
class PredictionResult:

    symbol: str

    date: str

    q10_return: float

    q50_return: float

    q90_return: float

    q10_drawdown: float

    q50_drawdown: float

    q90_drawdown: float

    q10_time: float

    q50_time: float

    q90_time: float

    ranking_score: float