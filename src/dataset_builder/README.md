# Dataset builder package

`src.dataset_builder` materializes leakage-safe, model-ready fold datasets from
joined observations, walk-forward plans, and selected feature schemas.

## Structure

- `leakage.py` audits fold boundaries and label availability.
- `ranking_groups.py` creates complete date-based learning-to-rank groups.
- `model_contracts.py` defines dataset identities and payloads.
- `model_materializer.py` builds family/target/horizon/fold matrices.
- `supervised_dataset.py` orchestrates the fold build.
- `model_artifact.py` atomically persists and reloads datasets.

## Flow

```text
joined observations + walk-forward plan + selected schemas
  -> leakage audit -> family-specific materialization
  -> ranking groups/sample weights -> immutable model-dataset artifacts
```

Inputs are explicit feature/target lineage, fold plans, feature-selection
artifacts, and dataset configuration. Outputs are `TargetFoldDataset` objects,
build reports, and references keyed by `ModelDatasetKey`.

## Public API

Use `SupervisedWalkForwardDatasetBuilder` for the complete graph,
`TargetFoldDatasetMaterializer` for one dataset, and the artifact reader/writer
for persistence. `RankingGroupBuilder` is the supported ranking-group utility.

Training, evaluation, and registry behavior are downstream. No selection may be
refit here, and validation/test observations must remain isolated from fitting.
