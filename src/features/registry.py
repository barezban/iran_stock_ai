from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator

from config.feature_registry import DEFAULT_FEATURE_SETTINGS, FeatureSettings
from .base import BaseFeatureGenerator


class FeatureRegistry:
    """
    Global registry of feature generators.

    Keeps insertion order.
    """

    def __init__(
        self,
        settings: FeatureSettings = DEFAULT_FEATURE_SETTINGS,
    ) -> None:

        self.settings = settings
        self._registry: OrderedDict[str, BaseFeatureGenerator] = OrderedDict()

    # ---------------------------------------

    def register(
        self,
        feature: BaseFeatureGenerator,
    ) -> bool:

        if not feature.enabled or not self.settings.is_enabled(feature.category):
            return False

        name = feature.name

        if name in self._registry:

            raise ValueError(
                f"{name} already registered."
            )

        self._registry[name] = feature
        return True

    # ---------------------------------------

    def unregister(self, name: str) -> None:

        self._registry.pop(name)

    # ---------------------------------------

    def get(self, name: str) -> BaseFeatureGenerator:

        return self._registry[name]

    # ---------------------------------------

    def exists(self, name: str) -> bool:

        return name in self._registry

    # ---------------------------------------

    def list_features(self) -> list[str]:

        return list(self._registry.keys())

    # ---------------------------------------

    def values(self):

        return self._registry.values()

    # ---------------------------------------

    def clear(self) -> None:

        self._registry.clear()

    # ---------------------------------------

    def __len__(self) -> int:

        return len(self._registry)

    # ---------------------------------------

    def __iter__(self) -> Iterator[BaseFeatureGenerator]:

        return iter(self._registry.values())
