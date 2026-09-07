# Iran Stock AI source packages

The `src` namespace contains the production data, research, model lifecycle,
daily scoring, and portfolio-decision layers. Each child package has its own
README with contracts and operational details.

## Dependency direction

```text
config + core
  -> loaders -> preprocessing -> features
  -> targets + validation + feature_selection
  -> dataset_builder -> models -> evaluation -> backtest
  -> refit -> registry
  -> inference -> portfolio

execution composes these layers; domain packages do not import execution.
```

Daily operation intentionally splits into two graphs:

```text
daily preparation -> explicit daily feature reference
                                      + pinned champion -> inference
explicit prediction + holdings/tradability/covariance -> portfolio intents
```

## Package map

| Package | Primary responsibility |
| --- | --- |
| `core` | Neutral types, artifacts, provenance, cache, and errors. |
| `loaders` | External CSV and metadata ingestion. |
| `preprocessing` | Canonical processed market-data artifacts. |
| `features` | Causal per-symbol and cross-sectional features. |
| `targets` | Offline future-path labels. |
| `validation` | Feature/target joins and temporal folds. |
| `feature_selection` | Fold-safe unsupervised/supervised schemas. |
| `dataset_builder` | Model-ready fold datasets and ranking groups. |
| `models` | Fold training and held-out predictions. |
| `evaluation` | Read-only OOF metrics and acceptance evidence. |
| `backtest` | Event-driven held-out portfolio simulation. |
| `refit` | Registry-independent production estimator fitting. |
| `registry` | Candidate bundles, promotion, champion, and rollback. |
| `inference` | Pinned-champion daily scoring. |
| `portfolio` | Risk filtering, optimization, and order intents. |
| `execution` | Application-level workflow composition. |

Cross-package consumers should import documented public names from each
package's `__init__.py`. Persisted boundaries use explicit immutable references,
checksums, schema/configuration fingerprints, and atomic publication. “Latest”
resolution is avoided wherever it could mix generations or violate lineage.
