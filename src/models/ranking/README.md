# Ranking model package

`src.models.ranking` implements Stage B learning-to-rank with daily
cross-sectional groups and NDCG-oriented training.

## Structure and flow

- `contracts.py` defines ranking metrics, reports, failures, and run results.
- `estimator.py` adapts the XGBoost `rank:ndcg` backend.
- `metrics.py` validates relevance grades and computes ranking metrics.
- `training.py` fits and predicts complete date groups.

```text
grouped fold dataset -> validate date groups/relevance grades
                     -> ranker fit -> ranking scores + held-out metrics
```

Inputs are explicit target/horizon/fold datasets with ordered features, group
boundaries, relevance grades, and optional recency group weights. Outputs are
ranking scores, metrics, reports, and artifact references.

Use `NDCGRankingTrainingPipeline` for the full flow or
`NDCGRankingModelTrainer` for one fit. Incomplete or reordered groups must be
rejected; deterministic symbol tie-breaking is applied downstream at inference.
