from .csv_loader import CSVLoader
from .stock_directory_loader import StockDirectoryLoader
from .market_loader import MarketLoader
from .metadata_loader import MetadataLoader


class LoaderFactory:

    LOADERS = {

        "csv": CSVLoader,

        "directory": StockDirectoryLoader,

        "market": MarketLoader,

        "metadata": MetadataLoader

    }

    @classmethod
    def create(cls, loader_name):

        if loader_name not in cls.LOADERS:

            raise ValueError(

                f"Unknown loader: {loader_name}"

            )

        return cls.LOADERS[loader_name]()