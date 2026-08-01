from abc import ABC
from abc import abstractmethod


class BaseLoader(ABC):
    """
    Base class for all data loaders.
    """

    @abstractmethod
    def load(self):
        """
        Load data.
        """
        raise NotImplementedError