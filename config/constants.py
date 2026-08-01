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

FORECAST_HORIZON: int = 5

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
# Date column
# ======================================

DATE_COLUMN = "J-Date"

SYMBOL_COLUMN = "Symbol"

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

TARGET_MAX_DRAWDOWN = "Target_MaxDrawdown"

TARGET_TIME_TO_PEAK = "Target_TimeToPeak"

TARGET_RELEVANCE = "Target_Relevance"