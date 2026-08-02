"""Strict, typed, thread-safe object registry."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from threading import RLock
from types import MappingProxyType
from typing import Generic, TypeVar

from .exceptions import DuplicateRegistrationError, RegistrationNotFoundError


ItemT = TypeVar("ItemT")


class Registry(Generic[ItemT]):
    """Store named objects without allowing accidental replacement.

    Parameters
    ----------
    item_type:
        Optional runtime type constraint for registered objects.
    """

    def __init__(
        self,
        item_type: type[ItemT] | tuple[type[ItemT], ...] | None = None,
    ) -> None:
        self._item_type = item_type
        self._items: dict[str, ItemT] = {}
        self._lock = RLock()

    @staticmethod
    def _validate_name(name: str) -> str:
        if not isinstance(name, str):
            raise TypeError("Registry names must be strings.")
        normalized = name.strip()
        if not normalized:
            raise ValueError("Registry names cannot be blank.")
        return normalized

    def _validate_item(self, item: ItemT) -> None:
        if self._item_type is not None and not isinstance(item, self._item_type):
            expected = (
                ", ".join(item_type.__name__ for item_type in self._item_type)
                if isinstance(self._item_type, tuple)
                else self._item_type.__name__
            )
            raise TypeError(
                f"Registry item must be an instance of {expected}; "
                f"received {type(item).__name__}."
            )

    def register(self, name: str, item: ItemT) -> ItemT:
        """Register a new item or fail if its normalized name exists."""
        normalized = self._validate_name(name)
        self._validate_item(item)
        with self._lock:
            if normalized in self._items:
                raise DuplicateRegistrationError(
                    f"Registry name {normalized!r} is already registered."
                )
            self._items[normalized] = item
        return item

    def replace(self, name: str, item: ItemT) -> ItemT:
        """Explicitly replace an existing item and return the previous value."""
        normalized = self._validate_name(name)
        self._validate_item(item)
        with self._lock:
            if normalized not in self._items:
                raise RegistrationNotFoundError(normalized)
            previous = self._items[normalized]
            self._items[normalized] = item
            return previous

    def unregister(self, name: str) -> ItemT:
        """Remove and return an item."""
        normalized = self._validate_name(name)
        with self._lock:
            try:
                return self._items.pop(normalized)
            except KeyError as exc:
                raise RegistrationNotFoundError(normalized) from exc

    def get(self, name: str) -> ItemT:
        """Return a registered item by name."""
        normalized = self._validate_name(name)
        with self._lock:
            try:
                return self._items[normalized]
            except KeyError as exc:
                raise RegistrationNotFoundError(normalized) from exc

    def exists(self, name: str) -> bool:
        """Return whether a normalized name is registered."""
        normalized = self._validate_name(name)
        with self._lock:
            return normalized in self._items

    def keys(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._items)

    def values(self) -> tuple[ItemT, ...]:
        with self._lock:
            return tuple(self._items.values())

    def items(self) -> tuple[tuple[str, ItemT], ...]:
        with self._lock:
            return tuple(self._items.items())

    def snapshot(self) -> Mapping[str, ItemT]:
        """Return an immutable point-in-time mapping."""
        with self._lock:
            return MappingProxyType(dict(self._items))

    def clear(self) -> tuple[ItemT, ...]:
        """Remove every item and return the previous values."""
        with self._lock:
            previous = tuple(self._items.values())
            self._items.clear()
            return previous

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return self.exists(name)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def __iter__(self) -> Iterator[ItemT]:
        return iter(self.values())
