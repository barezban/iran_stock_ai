from abc import ABC
from abc import abstractmethod


class BasePreprocessor(ABC):
    """
    Abstract base class for preprocessors
    """

    @abstractmethod
    def fit(self, data):
        pass

    @abstractmethod
    def transform(self, data):
        pass

    def fit_transform(self, data):
        self.fit(data)
        return self.transform(data)