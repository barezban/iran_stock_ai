from abc import ABC
from abc import abstractmethod


class PipelineStage(ABC):

    def __init__(
        self,
        name,
        dependencies=None,
        cache=False,
    ):

        self.name = name

        self.dependencies = dependencies or []

        self.cache_enabled = cache

    @abstractmethod
    def fit(self, data):

        pass

    @abstractmethod
    def transform(self, data):

        pass