"""
Project-wide constants.
"""

# ======================================
# Randomness
# ======================================

RANDOM_STATE: int = 42

# ======================================
# Prediction Horizon
# ======================================

FORECAST_HORIZONS: tuple[int, ...] = (10,)

# ======================================
# Walk-forward split
# ======================================

TRAIN_YEARS = 6

VALIDATION_YEARS = 1

TEST_YEARS = 1

# ======================================
# Ranking
# ======================================

TOP_K = 10

BUY_K = 3

# ======================================
# Quantile Levels
# ======================================

QUANTILES = (

    0.10,

    0.50,

    0.90

)

# ======================================
# Parallel processing
# ======================================

N_JOBS = -1

# ======================================
# File types
# ======================================

CSV_EXTENSION = ".csv"

MODEL_EXTENSION = ".joblib"

# ======================================
# Date columns
# ======================================

DATE_COLUMN: str = "Date"

JALALI_DATE_COLUMN: str = "J-Date"

WEEKDAY_COLUMN: str = "Weekday"

VALUE: str = "Value"

SYMBOL_COLUMN: str = "Symbol"

# ======================================
# Price columns
# ======================================

OPEN = "Open"

HIGH = "High"

LOW = "Low"

CLOSE = "Close"

FINAL = "Final"

VOLUME = "Volume"

# ======================================
# Stage-A Targets
# ======================================

TARGET_MAX_RETURN = "Target_MaxReturn"

# Canonical schema-v2 downside targets. They become active target-table columns
# only when the coordinated schema and generator migration is implemented.
TARGET_PRE_PEAK_DRAWDOWN = "Target_PrePeakDrawdown"

TARGET_MAX_ADVERSE_EXCURSION = "Target_MaxAdverseExcursion"

# Temporary schema-v1 compatibility constant. Active v1 consumers still import
# this name; remove it after every target-schema consumer has migrated.
TARGET_MAX_DRAWDOWN = "Target_MaxDrawdown"

TARGET_TIME_TO_PEAK = "Target_TimeToPeak"

TARGET_RELEVANCE = "Target_Relevance"
