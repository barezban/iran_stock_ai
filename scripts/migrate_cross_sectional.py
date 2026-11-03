"""Publish a verified Parquet copy of the current single-file joblib panel."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import pyarrow.parquet as pq

from config.paths import Paths
from src.core.artifacts import ArtifactManifest, ArtifactPartition, sha256_file
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.features.cross_sectional_artifact import (
    CrossSectionalArtifactReader, CrossSectionalArtifactWriter,
    CrossSectionalArtifactWriterConfig, PARQUET_PAYLOAD_NAME,
    _fsync_directory, _fsync_file,
)


def migrate(paths: Paths, *, activate: bool = False):
    """Convert under the publication lock without rewriting the source generation."""
    reader = CrossSectionalArtifactReader(paths)
    writer = CrossSectionalArtifactWriter(paths, config=CrossSectionalArtifactWriterConfig(format_version="3"))
    with writer._publication_lock():
        source = reader.latest()
        old = source.load(paths.data_dir, verify_partitions=True)
        if (old.storage_format, old.format_version, len(old.partitions)) != ("joblib", "2", 1):
            raise ArtifactContractError("Conversion requires a single format-2 joblib payload.")
        frame = joblib.load(old.partitions[0].resolve(source.resolve(paths.data_dir).parent))
        if len(frame) != old.rows or fingerprint(frame) != old.data_fingerprint:
            raise ArtifactContractError("Legacy data does not match its manifest.")
        with tempfile.TemporaryDirectory(dir=writer.root, prefix=".migration-") as temp:
            staging = Path(temp) / "generation"
            staging.mkdir()
            path = staging / PARQUET_PAYLOAD_NAME
            writer._write_parquet(frame, path)
            _fsync_file(path)
            # Compare every value and dtype in bounded groups, including missing values.
            start = 0
            with pq.ParquetFile(path) as parquet:
                for i in range(parquet.num_row_groups):
                    actual = parquet.read_row_group(i, use_threads=False).to_pandas(use_threads=False)
                    end = start + len(actual)
                    pd.testing.assert_frame_equal(actual, frame.iloc[start:end].reset_index(drop=True),
                                                  check_exact=True)
                    start = end
            if start != old.rows:
                raise ArtifactContractError("Converted row count differs from source.")
            del frame
            manifest = ArtifactManifest.create(
                stage=old.stage, name=old.name, schema_version=old.schema_version,
                storage_format="parquet", format_version="3", producer="cross_sectional_migration",
                configuration_fingerprint=old.configuration_fingerprint, code_version=old.code_version,
                data_fingerprint=old.data_fingerprint, columns=old.columns, rows=old.rows,
                source_artifacts=old.source_artifacts, partition_by=old.partition_by,
                partitions=(ArtifactPartition(relative_path=path.name, sha256=sha256_file(path),
                                              size_bytes=path.stat().st_size, rows=old.rows),),
                attributes={**old.attributes, "row_group_size": writer.config.row_group_size,
                            "converted_from": source.artifact_id},
            )
            destination = writer.root / manifest.artifact_id
            if not destination.exists():
                metadata = staging / "manifest.json"
                metadata.write_text(manifest.to_json(), encoding="utf-8")
                _fsync_file(metadata)
                _fsync_directory(staging)
                os.rename(staging, destination)
                _fsync_directory(writer.root)
            ref = writer._reference(manifest, destination / "manifest.json")
            ref.load(paths.data_dir, verify_partitions=True)
            if activate:
                writer._publish_latest(ref)
            return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activate", action="store_true", help="Also update LATEST.json.")
    args = parser.parse_args()
    print(json.dumps(migrate(Paths.from_env(), activate=args.activate).to_dict(), indent=2))
