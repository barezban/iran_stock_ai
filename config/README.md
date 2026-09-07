# Configuration package

`config` is the composition root for environment-independent settings, path
profiles, column constants, feature switches, and logging setup. Runtime code
should obtain locations and policy values here instead of embedding paths or
environment lookups in domain packages.

## Responsibilities

- `paths.py` defines immutable offline and isolated daily path profiles.
- `settings.py` reads and validates environment variables.
- `constants.py` owns canonical market-data and schema names.
- `feature_registry.py` defines feature-group enablement.
- `logging_config.py` configures application logging.

## Flow

```text
environment variables -> Settings -> Paths/FeatureSettings
                                  -> execution coordinators
```

Inputs are environment variables and explicit constructor overrides. Outputs
are validated configuration objects; this package does not read market data or
write artifacts.

## Public API

Import `Settings`, `Paths`, `FeatureSettings`, and their `DEFAULT_*` instances
from `config`. Prefer injecting a `Paths` or `Settings` instance into a
coordinator so tests and daily/offline runs cannot accidentally share storage.

When adding a setting, validate it at construction, document its environment
variable, include it in the relevant deterministic fingerprint, and avoid
creating dependencies from `config` back into `src`.
