from .cleaning import DataCleaner
from .validation import FinancialDataValidator
from .duplicate_handler import DuplicateHandler
from .missing_values import MissingValueHandler
from .outliers import OutlierDetector
from .normalization import PriceNormalizer


class PreprocessingPipeline:

    def __init__(self):

        self.steps = [

            FinancialDataValidator(),

            DataCleaner(),

            DuplicateHandler(),

            MissingValueHandler(),

            OutlierDetector(),

            PriceNormalizer()

        ]

    def transform(self, df):

        for step in self.steps:

            df = step.transform(df)

        return df