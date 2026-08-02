class IranStockAIException(Exception):
    """Base exception."""


class DataValidationError(IranStockAIException, ValueError):
    """Raised when market data violates its required schema or invariants."""


class FeatureGenerationError(IranStockAIException, RuntimeError):
    """Raised at the feature-pipeline boundary when generation fails."""


class ModelTrainingError(IranStockAIException, ValueError):
    """Raised when training output or artifact metadata is invalid."""


class PredictionError(IranStockAIException, ValueError):
    """Raised when prediction output violates its contract."""


class CacheError(IranStockAIException):
    """Base exception for cache operations."""


class CacheMissError(CacheError):
    """Raised when a requested cache identity is unavailable."""


class CacheCorruptionError(CacheError):
    """Raised when cached metadata or artifact integrity validation fails."""


class PipelineNotFittedError(IranStockAIException):
    """Raised when pipeline transformation is requested before fitting."""


class PipelineDependencyError(IranStockAIException):
    """Raised when a pipeline dependency graph is invalid."""


class RegistryError(IranStockAIException):
    """Base exception for registry operations."""


class DuplicateRegistrationError(RegistryError):
    """Raised when a name is registered more than once."""


class RegistrationNotFoundError(RegistryError, KeyError):
    """Raised when a requested registry name does not exist."""
