from dataclasses import dataclass


@dataclass
class TrainingResult:

    train_score: float

    validation_score: float

    best_iteration: int


@dataclass
class EvaluationResult:

    mae: float

    rmse: float

    pinball_loss: float

    ndcg: float