"""Tests for the strict, typed core registry."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from src.core.exceptions import (
    DuplicateRegistrationError,
    RegistrationNotFoundError,
)
from src.core.registry import Registry


def test_register_and_get_preserve_insertion_order() -> None:
    registry = Registry[int]()

    assert registry.register("first", 1) == 1
    registry.register("second", 2)

    assert registry.get("first") == 1
    assert registry.keys() == ("first", "second")
    assert registry.values() == (1, 2)
    assert registry.items() == (("first", 1), ("second", 2))
    assert tuple(registry) == (1, 2)


def test_names_are_trimmed_and_blank_names_rejected() -> None:
    registry = Registry[int]()
    registry.register("  model  ", 1)

    assert registry.exists("model")
    assert registry.get(" model ") == 1
    with pytest.raises(ValueError, match="cannot be blank"):
        registry.register("   ", 2)


def test_duplicate_registration_is_rejected_without_mutation() -> None:
    registry = Registry[int]()
    registry.register("model", 1)

    with pytest.raises(DuplicateRegistrationError, match="already registered"):
        registry.register("model", 2)

    assert registry.get("model") == 1


def test_replacement_must_be_explicit_and_returns_previous_item() -> None:
    registry = Registry[int]()
    registry.register("model", 1)

    previous = registry.replace("model", 2)

    assert previous == 1
    assert registry.get("model") == 2


def test_replace_and_get_missing_name_raise_dedicated_error() -> None:
    registry = Registry[int]()

    with pytest.raises(RegistrationNotFoundError):
        registry.get("missing")
    with pytest.raises(RegistrationNotFoundError):
        registry.replace("missing", 1)
    with pytest.raises(RegistrationNotFoundError):
        registry.unregister("missing")


def test_optional_runtime_item_type_is_enforced() -> None:
    registry = Registry[int](item_type=int)
    registry.register("valid", 1)

    with pytest.raises(TypeError, match="instance of int"):
        registry.register("invalid", "one")  # type: ignore[arg-type]


def test_snapshot_is_immutable_and_isolated_from_future_changes() -> None:
    registry = Registry[int]()
    registry.register("first", 1)
    snapshot = registry.snapshot()
    registry.register("second", 2)

    assert dict(snapshot) == {"first": 1}
    with pytest.raises(TypeError):
        snapshot["third"] = 3  # type: ignore[index]


def test_unregister_and_clear_return_removed_values() -> None:
    registry = Registry[int]()
    registry.register("first", 1)
    registry.register("second", 2)

    assert registry.unregister("first") == 1
    assert "first" not in registry
    assert registry.clear() == (2,)
    assert len(registry) == 0


def test_concurrent_duplicate_registration_has_one_winner() -> None:
    registry = Registry[int]()

    def register(value: int) -> bool:
        try:
            registry.register("shared", value)
        except DuplicateRegistrationError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as executor:
        outcomes = list(executor.map(register, range(32)))

    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 31
    assert len(registry) == 1
