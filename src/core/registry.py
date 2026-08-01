class Registry:
    """
    Generic registry used for features,
    models, targets, etc.
    """

    def __init__(self):

        self._items = {}

    def register(self, name, obj):

        self._items[name] = obj

    def get(self, name):

        return self._items[name]

    def keys(self):

        return list(self._items.keys())

    def values(self):

        return list(self._items.values())