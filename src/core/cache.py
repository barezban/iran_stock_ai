import joblib
from pathlib import Path


class CacheManager:

    def __init__(self, cache_dir):

        self.cache_dir = Path(cache_dir)

        self.cache_dir.mkdir(exist_ok=True)

    def exists(self, key):

        return (self.cache_dir / f"{key}.joblib").exists()

    def load(self, key):

        return joblib.load(
            self.cache_dir / f"{key}.joblib"
        )

    def save(self, key, obj):

        joblib.dump(
            obj,
            self.cache_dir / f"{key}.joblib"
        )