from pathlib import Path


class Paths:
    """
    Centralized project paths.
    """

    PROJECT_ROOT = Path(__file__).resolve().parent.parent

    # -------------------------------
    # Data directories
    # -------------------------------

    DATA_DIR = PROJECT_ROOT / "data"

    RAW_DATA_DIR = DATA_DIR / "raw"

    PROCESSED_DATA_DIR = DATA_DIR / "processed"

    FEATURE_DATA_DIR = DATA_DIR / "features"

    TARGET_DATA_DIR = DATA_DIR / "targets"

    MODEL_DATA_DIR = DATA_DIR / "models"

    PREDICTION_DATA_DIR = DATA_DIR / "predictions"

    CACHE_DATA_DIR = DATA_DIR / "cache"

    # -------------------------------
    # Other directories
    # -------------------------------

    LOG_DIR = PROJECT_ROOT / "logs"

    NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

    TEST_DIR = PROJECT_ROOT / "tests"

    SCRIPT_DIR = PROJECT_ROOT / "scripts"

    # -------------------------------
    # Create missing directories
    # -------------------------------

    @classmethod
    def create_directories(cls):

        dirs = [

            cls.DATA_DIR,
            cls.RAW_DATA_DIR,
            cls.PROCESSED_DATA_DIR,
            cls.FEATURE_DATA_DIR,
            cls.TARGET_DATA_DIR,
            cls.MODEL_DATA_DIR,
            cls.PREDICTION_DATA_DIR,
            cls.CACHE_DATA_DIR,

            cls.LOG_DIR,

            cls.NOTEBOOK_DIR,

            cls.TEST_DIR,

            cls.SCRIPT_DIR

        ]

        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)