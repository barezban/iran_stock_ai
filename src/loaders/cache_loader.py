import joblib


class CacheLoader:

    def save(self, path, obj):

        joblib.dump(obj, path)

    def load(self, path):

        return joblib.load(path)