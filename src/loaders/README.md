# Loaders package

`src.loaders` converts external CSV files and metadata into validated in-memory
stock frames. It is the ingestion boundary for both offline training and the
isolated daily-preparation workflow.

## Structure

- `csv_loader.py` reads one CSV with encoding, size, and parse policy.
- `stock_directory_loader.py` loads a symbol universe and reports per-file
  failures.
- `market_loader.py` and `metadata_loader.py` load market/context metadata.
- `validator.py` performs ingestion-level data validation.
- `loader_factory.py`, `base_loader.py` provide construction abstractions.
- `error_boundary.py`, `exceptions.py` normalize operational failures.

## Flow

```text
explicit directory/files -> parse -> normalize symbol identity -> validate
                         -> DirectoryLoadResult + DirectoryLoadReport
```

Inputs are explicit source paths and loader configurations. Outputs are stock
DataFrames plus lightweight reports; persistence belongs to preprocessing and
later stages.

## Public API

Use `StockDirectoryLoader` for a universe, `CSVLoader` for one file, and
`MarketLoader`/`MetadataLoader` for auxiliary sources. Configure behavior with
the matching immutable `*Config` class. Catch specific loader exceptions when
an operational boundary needs recovery.

This package may depend on `config` and `src.core`; it must not depend on
features, targets, models, or downstream execution coordinators.
