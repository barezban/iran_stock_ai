class IranStockAIException(Exception):
    """Base exception."""


class DataValidationError(IranStockAIException):
    pass


class FeatureGenerationError(IranStockAIException):
    pass


class TargetGenerationError(IranStockAIException):
    pass


class ModelTrainingError(IranStockAIException):
    pass


class PredictionError(IranStockAIException):
    pass