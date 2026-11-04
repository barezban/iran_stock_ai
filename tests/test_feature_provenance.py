"""The block verifier must retain persisted pandas fingerprint compatibility."""
import numpy as np
import pandas as pd
import pytest

from src.core.cache import fingerprint
from src.dataset_builder.feature_provenance import fingerprint_feature_blocks


@pytest.mark.parametrize("block_size", [1, 2, 32])
@pytest.mark.parametrize("rows", [0, 5])
def test_block_fingerprint_matches_existing_contract(block_size, rows):
    frame = pd.DataFrame({
        "float32": pd.Series([1, np.nan, -0., np.inf, 5], dtype="float32"),
        "float64": [2., 3., np.nan, 0., 5.],
        "integer": [1, 2, 3, 4, 5],
        "nullable": pd.Series([1, None, 3, 4, 5], dtype="Int64"),
        "boolean": pd.Series([True, None, False, True, False], dtype="boolean"),
    }).iloc[:rows]
    frame.index.name = "observation"
    reads = []

    def read(names):
        reads.append(names)
        return frame.loc[:, names]

    result = fingerprint_feature_blocks(tuple(frame.columns), frame.index, read,
                                        block_size=block_size)
    assert result == fingerprint(frame)
    assert max(map(len, reads)) <= block_size


@pytest.mark.parametrize("change", ["value", "dtype", "order"])
def test_changed_candidate_provenance_is_detected(change):
    original = pd.DataFrame({"a": [1., 2.], "b": [3., 4.]})
    changed = original.copy()
    if change == "value":
        changed.loc[0, "a"] = 9.
    elif change == "dtype":
        changed["a"] = changed.a.astype("float32")
    else:
        changed = changed[["b", "a"]]
    actual = fingerprint_feature_blocks(tuple(changed.columns), changed.index,
                                        lambda names: changed.loc[:, names], block_size=1)
    assert actual == fingerprint(changed)
    assert actual != fingerprint(original)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_invalid_block_size(bad):
    with pytest.raises(ValueError, match="block_size"):
        fingerprint_feature_blocks(("a",), pd.RangeIndex(1), lambda _: None,
                                   block_size=bad)


@pytest.mark.parametrize("misalignment", ["index", "columns"])
def test_rejects_misaligned_blocks(misalignment):
    frame = pd.DataFrame({"a": [1., 2.], "b": [3., 4.]})
    bad = frame.iloc[::-1] if misalignment == "index" else frame[["b", "a"]]
    with pytest.raises(ValueError, match="alignment"):
        fingerprint_feature_blocks(tuple(frame.columns), frame.index, lambda _: bad)
