"""Public JSON I/O for explicit registry control-plane references."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

from src.core.exceptions import ArtifactContractError

from ._codec import (
    decode_bundle_reference,
    decode_champion_reference,
    encode_bundle_reference,
    encode_champion_reference,
)
from .contracts import ChampionReference, ProductionModelBundleReference


def bundle_reference_to_dict(value: ProductionModelBundleReference) -> dict[str, object]:
    if not isinstance(value, ProductionModelBundleReference):
        raise TypeError("value must be ProductionModelBundleReference.")
    return encode_bundle_reference(value)


def champion_reference_to_dict(value: ChampionReference) -> dict[str, object]:
    if not isinstance(value, ChampionReference):
        raise TypeError("value must be ChampionReference.")
    return encode_champion_reference(value)


def read_bundle_reference(path: str | Path) -> ProductionModelBundleReference:
    value = _read_mapping(path)
    payload = value.get("bundle_reference", value)
    return decode_bundle_reference(payload)


def read_champion_reference(path: str | Path) -> ChampionReference:
    value = _read_mapping(path)
    payload = value.get("champion", value)
    return decode_champion_reference(payload)


def _read_mapping(path: str | Path) -> Mapping[str, object]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactContractError("Control-plane reference file is invalid JSON.") from error
    if not isinstance(value, Mapping):
        raise ArtifactContractError("Control-plane reference file must contain an object.")
    return cast(Mapping[str, object], value)


__all__ = [
    "bundle_reference_to_dict",
    "champion_reference_to_dict",
    "read_bundle_reference",
    "read_champion_reference",
]
