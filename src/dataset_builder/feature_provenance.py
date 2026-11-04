"""Column-block verification compatible with existing pandas frame fingerprints."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import numpy as np
import pandas as pd


def fingerprint_feature_blocks(
    columns: tuple[str, ...], index: pd.Index,
    read: Callable[[tuple[str, ...]], pd.DataFrame], *, block_size: int = 32,
) -> str:
    """Hash ordered columns without retaining their combined value matrix.

    Uses pandas' ordered tuple-hash combination, including the index last,
    matching core.cache.fingerprint(DataFrame). Compatibility tests must be run
    on pandas upgrades. Memory is one value block plus one uint64 per row.
    """
    if type(block_size) is not int or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    if not columns or len(set(columns)) != len(columns):
        raise ValueError('columns must be nonempty and unique')
    hashes = np.full(len(index), np.uint64(0x345678), dtype=np.uint64)
    multiplier = np.uint64(1000003)
    count = len(columns) + 1
    position = 0
    dtypes: list[str] = []

    def combine(values: np.ndarray) -> None:
        nonlocal multiplier, position
        hashes[:] ^= values
        hashes[:] *= multiplier
        multiplier += np.uint64(82520 + 2 * (count - position))
        position += 1

    for offset in range(0, len(columns), block_size):
        names = columns[offset:offset + block_size]
        block = read(names)
        if tuple(block.columns) != names or not block.index.equals(index):
            raise ValueError('Feature blocks changed columns or observation alignment')
        dtypes.extend(str(dtype) for dtype in block.dtypes)
        for name in names:
            combine(pd.util.hash_pandas_object(block[name], index=False).to_numpy())
        del block
    combine(pd.util.hash_pandas_object(index, index=False).to_numpy())
    hashes += np.uint64(97531)
    digest = hashlib.sha256(b'pandas.DataFrame\0')
    digest.update(json.dumps(dict(columns=list(columns), dtypes=dtypes,
                                  index_names=[str(name) for name in index.names]),
                             sort_keys=True, separators=(',', ':')).encode())
    digest.update(hashes.tobytes())
    return digest.hexdigest()
