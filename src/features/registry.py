from __future__ import annotations

from collections import OrderedDict

from .base import BaseFeatureGenerator


class FeatureRegistry:
    """
    Global registry of feature generators.

    Keeps insertion order.
    """

    def __init__(self):

        self._registry = OrderedDict()

    # ---------------------------------------

    def register(
        self,
        feature: BaseFeatureGenerator,
    ):

        name = feature.name

        if name in self._registry:

            raise ValueError(
                f"{name} already registered."
            )

        self._registry[name] = feature

    # ---------------------------------------

    def unregister(self, name):

        self._registry.pop(name)

    # ---------------------------------------

    def get(self, name):

        return self._registry[name]

    # ---------------------------------------

    def exists(self, name):

        return name in self._registry

    # ---------------------------------------

    def list_features(self):

        return list(self._registry.keys())

    # ---------------------------------------

    def values(self):

        return self._registry.values()

    # ---------------------------------------

    def clear(self):

        self._registry.clear()

    # ---------------------------------------

    def __len__(self):

        return len(self._registry)

    # ---------------------------------------

    def __iter__(self):

        return iter(self._registry.values())