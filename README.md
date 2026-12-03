# Iran Stock AI

Iran Stock AI is a production-oriented quantitative research and daily decision
platform for the Iranian stock market. It processes daily histories for more
than 600 symbols, learns medium-horizon return and risk distributions, ranks the
cross section, and converts forecasts into risk-constrained portfolio proposals.

The primary objective is to identify comparatively low-risk, high-reward entry
opportunities over 5- and 10-trading-candle horizons. The system produces
auditable predictions and order intents; it does **not** submit broker orders.

> This software is a research and decision-support system, not financial advice.
> Historical or modelled performance does not guarantee future returns.

## Modeling approach

The project uses three layers:

1. **Stage A — forecasting**
   - Joint Q10/Q50/Q90 quantile models for maximum return (MR) and maximum
     adverse excursion over the full horizon (MAE).
   - Binary classifiers for return of at least 10% and MAE of at most 5%.
   - Isotonic calibration fitted on a chronologically separate calibration set.
2. **Stage B — cross-sectional ranking**
   - An XGBoost `rank:ndcg` model trained with complete daily symbol groups and
     relevance grades derived from maximum return and maximum adverse excursion.
3. **Portfolio construction**
   - Stage B creates the top-k funnel.
   - Stage A forecasts and calibrated probabilities filter unsafe candidates.
   - Tradability, liquidity, capacity, sector, covariance, turnover,
     transaction-cost, position, and cash constraints determine allocations.

Production coverage is versioned. The active schema v3 has five model routes per
horizon: two joint quantile models, two calibrated classifiers, and one ranker.
It removes pre-peak drawdown and time to peak from newly generated artifacts and
defines relevance, using percentage-point inputs, as
`MaxReturn^1.5 / (1 + 0.2 * MaxAdverseExcursion)`. See the
[schema-v3 target contract](docs/target_schema_v3.md). Schema-v1 and schema-v2
artifacts remain immutable and readable, but production workflows fail closed on
mixed or partial version coverage.

Derived forecast measures include:

```text
ExpectedReturn            = MR_Q50
UpsidePotential           = MR_Q90 - MR_Q50
DownsideRisk              = MR_Q50 - MR_Q10
Uncertainty               = MR_Q90 - MR_Q10
SkewnessProxy             = (MR_Q90 - MR_Q50) - (MR_Q50 - MR_Q10)
RiskAdjustedForecastScore = MR_Q50 / (Uncertainty + epsilon)
```

`RiskAdjustedForecastScore` is a forecast diagnostic and remains distinct from
the learned Stage B `RankingScore`.

## System architecture

```mermaid
flowchart TD
    Raw[Raw per-symbol CSV histories] --> Load[Ingestion and validation]
    Load --> Prep[Preprocessing]
    Prep --> PF[Per-symbol features]
    PF --> XF[Cross-sectional features]
    Prep --> Targets[Future-path targets]
    XF --> Join[Feature-target join]
    Targets --> Join
    Join --> WF[Walk-forward planning]
    WF --> FS[Fold-safe feature selection]
    FS --> DS[Model datasets]
    DS --> Train[Fold-model training]
    Train --> Eval[OOF evaluation]
    Eval --> BT[Event-driven backtesting]
    Eval --> Refit[Production refit]
    BT --> Refit
    Refit --> Candidate[Candidate model bundle]
    Candidate --> Promote[Explicit registry promotion]
    Promote --> Champion[CHAMPION.json]
    Champion --> Infer[Daily inference]
    DailyFeatures[Explicit daily feature artifact] --> Infer
    Infer --> Predictions[Daily prediction artifact]
    Predictions --> Portfolio[Decision and portfolio engine]
    Holdings[Holdings and market constraints] --> Portfolio
    Portfolio --> Intents[Auditable order intents]
```

The offline graph is a directed acyclic graph. Package boundaries keep
generation, evaluation, refit, registry control, inference, and portfolio
decisions separate. High-level composition belongs in `src.execution` and
operational scripts; domain packages do not import those entry points.

## Major workflows

### 1. Offline fold training and evidence

```text
ingestion
-> preprocessing
-> per-symbol features
-> cross-sectional features
-> targets
-> walk-forward planning
-> feature selection
-> dataset construction
-> fold-model training
-> evaluation
-> optional backtesting
```

Feature selection and hyperparameter search are training-boundary operations.
Validation/test predictions are persisted out of fold and are the only model
predictions used for evaluation and backtesting.

### 2. Production refit and registry

```text
accepted evaluation + accepted backtests + completed fold evidence
-> deterministic parameter selection
-> frozen production feature schemas
-> all mature canonical observations
-> chronological classifier calibration partitions
-> production estimator fitting
-> immutable candidate bundle
-> promotion gates
-> explicit compare-and-swap promotion
```

Refitting and promotion are intentionally separate. Fold models remain immutable
evaluation evidence, and production models use fold-independent identities.
`CHAMPION.json` is an atomically replaced pointer to one complete bundle.

### 3. Daily preparation and inference

Daily market-data preparation is isolated from offline data storage:

```text
daily raw data
-> daily preprocessing
-> daily per-symbol features
-> daily cross-sectional feature artifact
-> explicit feature reference
```

Daily inference then pins `CHAMPION.json` once, validates complete model coverage,
selects one common feature date, applies every frozen feature schema in exact
name/order/dtype form, predicts all families, assembles a wide forecast, and
atomically publishes it. A running inference job never changes champion midway.

Production coverage follows the explicit target schema. Schema v3 requires five
models per horizon (`2 + 2 + 1`): MaxReturn and MaxAdverseExcursion quantile
models, two event classifiers, and one relevance ranker. Registry and inference
reject partial, mixed-version, or target-manifest-incompatible bundles before
loading estimators. Historical schema-v1 (`3 + 2 + 1`) and schema-v2
(`4 + 2 + 1`) bundles remain versioned compatibility inputs, not v3 evidence.

### 4. Decision and portfolio construction

```text
explicit prediction reference + immutable holdings snapshot
-> deterministic Stage B top-k per horizon
-> Stage A risk/probability filters
-> complete-horizon combination
-> tradability/liquidity/capacity checks
-> constrained deterministic optimization
-> lot-aware order intents
-> atomic decision generation
```

The final position count is supplied by the user in each decision request. When
too few candidates are safe, the configured policy fails closed or retains
cash; unsafe symbols are never added merely to satisfy cardinality.

## Repository structure

```text
iran_stock_ai/
├── config/                  # Paths, settings, constants, logging
├── data/                    # Immutable and operational artifacts
├── docs/                    # Project context and design documentation
├── logs/                    # Runtime logs
├── notebooks/               # Exploratory analysis (not production logic)
├── scripts/                 # Operational CLI entry points
├── src/
│   ├── core/                # Neutral artifacts, provenance, cache, errors
│   ├── loaders/             # CSV and metadata ingestion
│   ├── preprocessing/       # Canonical market-data preparation
│   ├── features/            # Causal feature generation
│   ├── targets/             # Offline future-path labels
│   ├── validation/          # Temporal joins and fold planning
│   ├── feature_selection/   # Fold-safe schema selection
│   ├── dataset_builder/     # Model-ready fold datasets
│   ├── models/              # Fold training and held-out predictions
│   ├── evaluation/          # OOF metrics and acceptance
│   ├── backtest/            # Event-driven execution simulation
│   ├── refit/               # Registry-independent production refitting
│   ├── registry/            # Bundles, promotion, champion, rollback
│   ├── inference/           # Champion-pinned daily scoring
│   ├── portfolio/           # Decisions, optimization, order intents
│   └── execution/           # End-to-end application orchestration
└── tests/                   # Unit, integration, boundary, and failure tests
```

See [the source package map](src/README.md) and the `README.md` inside each
package for its public API, responsibilities, inputs, outputs, and dependency
rules. The longer historical specification is in
[docs/project_context.md](docs/project_context.md).

## Data contract and storage

The raw universe is one CSV file per symbol. Expected market fields include a
Gregorian `Date` index and columns such as `J-Date`, `Weekday`, `Value`,
`Volume`, `Open`, `High`, `Low`, `Close`, and `Final`. Loaders and preprocessing
enforce the exact canonical schema and explicitly handle duplicates, missing
values, corporate actions, listing history, calendar alignment, and data quality.

Default storage areas are:

| Path | Contents |
| --- | --- |
| `data/raw/` | Offline source CSV files. |
| `data/processed/` | Canonical offline market histories. |
| `data/features/` | Per-symbol and cross-sectional offline features. |
| `data/targets/` | Canonical target datasets. |
| `data/datasets/` | Fold-specific model datasets. |
| `data/models/trained/` | Immutable fold models. |
| `data/models/production/` | Immutable production refits. |
| `data/models/registry/` | Bundles, events, and `CHAMPION.json`. |
| `data/evaluation/` | Evaluation generations. |
| `data/backtests/` | Backtest generations. |
| `data/inference/` | Isolated daily raw, processed, feature, and cache data. |
| `data/predictions/daily/<date>/` | Daily prediction generations. |
| `data/predictions/portfolio/<date>/` | Decisions and order intents. |

Persisted stages use immutable references, SHA-256 checksums, schema versions,
configuration/data/code fingerprints, and source lineage. Writers stage complete
payloads, flush and checksum them, write the manifest last, and atomically rename
the generation so readers never observe partial output.

## Completed-run publication

Preprocessing and per-symbol features publish a completed collection only after
all requested symbols succeed. Automatic universe discovery pins that collection,
rather than combining individual symbol `LATEST.json` pointers. Interrupted or
partial runs leave the previous `LATEST_COMPLETED.json` active.

Fold training, training with evaluation/optional backtesting, and daily preparation
also publish a complete pipeline-run manifest. It records the required stage order,
universe, configuration/code identity, and exact checksummed output references.
Results expose `run_reference`, and the training CLI includes it in its JSON output.
Completion is distinct from evaluation acceptance and model promotion.

See [completed runs](docs/completed_runs.md) for storage locations, verification,
retry/concurrency semantics, and migration from existing artifact stores. Legacy
stores require an upstream coordinator run or explicit references before automatic
universe discovery can resume; existing immutable artifacts remain usable.

## Requirements and setup

- Python **3.10 or newer** (3.11+ recommended).
- A Unix-like runtime for the current file-locking implementation.
- Core libraries: NumPy, pandas, SciPy, scikit-learn, XGBoost, joblib,
  `jdatetime`, and `pandas-ta`.
- Development tools: pytest and Ruff.
- Optuna is optional; deterministic grid search works without it.

This repository currently does not contain a committed dependency manifest or
lock file. Until one is added, create an isolated environment and install the
libraries above with versions compatible with your Python interpreter:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scipy scikit-learn xgboost joblib \
  jdatetime pandas-ta pytest ruff
```

Run all commands from the repository root so the `config`, `src`, and `scripts`
packages are importable.

## Configuration

`config.Settings` and `config.Paths` are immutable validated configuration
contracts. Defaults can be overridden with `IRAN_STOCK_AI_*` environment
variables. Common settings include:

```text
IRAN_STOCK_AI_PROJECT_ROOT
IRAN_STOCK_AI_DATA_DIR
IRAN_STOCK_AI_RAW_DATA_DIR
IRAN_STOCK_AI_PROCESSED_DATA_DIR
IRAN_STOCK_AI_FEATURE_DATA_DIR
IRAN_STOCK_AI_TARGET_DATA_DIR
IRAN_STOCK_AI_DATASET_DATA_DIR
IRAN_STOCK_AI_MODEL_DATA_DIR
IRAN_STOCK_AI_PREDICTION_DATA_DIR
IRAN_STOCK_AI_EVALUATION_DATA_DIR
IRAN_STOCK_AI_BACKTEST_DATA_DIR
IRAN_STOCK_AI_CACHE_DATA_DIR
IRAN_STOCK_AI_LOG_DIR
IRAN_STOCK_AI_FORECAST_HORIZONS     # comma-separated, e.g. 5,10
IRAN_STOCK_AI_QUANTILES             # comma-separated, e.g. 0.1,0.5,0.9
IRAN_STOCK_AI_TOP_K
IRAN_STOCK_AI_N_JOBS
IRAN_STOCK_AI_RANDOM_STATE
```

Daily preparation has dedicated overrides and otherwise defaults below
`data/inference/`:

```text
IRAN_STOCK_AI_INFERENCE_RAW_DATA_DIR
IRAN_STOCK_AI_INFERENCE_PROCESSED_DATA_DIR
IRAN_STOCK_AI_INFERENCE_FEATURE_DATA_DIR
IRAN_STOCK_AI_INFERENCE_CACHE_DATA_DIR
```

The daily profile shares models, the registry champion, and prediction output,
but must not write to offline raw, processed, feature, or cache directories.

## Operational commands

Every command prints a machine-readable JSON summary on success. Use `--help`
for the complete current contract.

```bash
# Offline graph through fold-model publication
python -m scripts.train_models --raw-source data/raw

# Explicit evaluation and backtesting requests
python -m scripts.evaluate_models path/to/evaluation-request.json
python -m scripts.backtest_models path/to/backtest-request.json

# Build a candidate; promotion remains a separate control-plane action
python -m scripts.refit_models path/to/refit-request.json > candidate.json
python -m scripts.promote_model_bundle candidate.json \
  --expected-current --operator USER --reason "approved production candidate"

# Registry inspection and rollback
python -m scripts.show_champion
python -m scripts.rollback_model_bundle path/to/prior-bundle.json \
  --expected-current --operator USER --reason "rollback"

# Score one explicit daily feature generation
python -m scripts.predict_today \
  --target-schema-version 2 \
  --feature-reference path/to/daily-feature-reference.json > prediction.json

# Build non-executable order intents from explicit point-in-time inputs
python -m scripts.build_portfolio \
  --prediction-reference prediction.json \
  --holdings-reference path/to/holdings.json \
  --tradability-snapshot path/to/tradability.json \
  --position-count 3
```

Daily preparation currently has a programmatic entry point,
`src.execution.DailyPreparationCoordinator`; pass its explicit
`cross_sectional_reference` to `DailyInferenceRequest`. Evaluation, backtest,
refit, inference, and portfolio workflows intentionally reject ambiguous or
implicitly discovered inputs.

## Python API

The primary application services are:

```python
from src.execution import DailyPreparationCoordinator, ProductionExecutionCoordinator
from src.execution.refit import ProductionModelRefitCoordinator
from src.inference import DailyInferenceCoordinator
from src.portfolio import PortfolioDecisionCoordinator
from src.registry import ChampionPromoter, ChampionPointerReader, RollbackManager
```

Prefer public names exported by each package's `__init__.py`. Construct typed
request/configuration contracts, inject explicit artifact references, and retain
the lightweight result. Large DataFrames are internal stage values and are
released by production coordinators when no longer needed.

## Testing and quality checks

Run the complete suite and static lint checks from the repository root:

```bash
python -m pytest
python -m ruff check config src scripts tests
```

Tests cover deterministic identities, leakage prevention, exact model coverage,
atomic/interrupted publication, corruption detection, concurrent promotion,
champion pinning, daily/offline storage isolation, schema/dtype validation,
portfolio constraints, lineage preservation, and failure modes.

When contributing:

- Preserve the package dependency direction and explicit-reference boundaries.
- Keep configuration immutable and include policy changes in fingerprints.
- Preserve feature order, names, dtypes, and source lineage.
- Never select hyperparameters or features using test data.
- Keep fold models immutable and separate refit from promotion.
- Keep daily inference scoring-only and portfolio outputs broker-independent.
- Add unit, integration, and failure-mode tests for every behavior change.
- Do not silently overwrite or expose partial artifacts.
