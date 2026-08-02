from datetime import datetime

from config.logging_config import setup_logger

from .metadata import StageMetadata

from .dependency import DependencyManager

from .cache import CacheManager

from config.paths import DEFAULT_PATHS, Paths


class Pipeline:

    def __init__(self, paths: Paths = DEFAULT_PATHS):

        self.logger = setup_logger(paths=paths)

        self.cache = CacheManager(paths.cache_data_dir)

        self.stages = []

        self.history = []

    def add_stage(self, stage):

        self.stages.append(stage)

    def run(self, data):

        DependencyManager.validate(self.stages)

        current = data

        for stage in self.stages:

            metadata = StageMetadata(stage.name)

            metadata.rows_before = len(current)

            metadata.start_time = datetime.now()

            self.logger.info(
                f"Running {stage.name}"
            )

            try:

                if (
                    stage.cache_enabled
                    and
                    self.cache.exists(stage.name)
                ):
                    current = self.cache.load(stage.name)
                    metadata.cached = True
                else:
                    current = stage.transform(current)
                    if stage.cache_enabled:
                        self.cache.save(
                            stage.name,
                            current
                        )
                metadata.success = True
            except Exception as e:
                metadata.message = str(e)
                self.logger.exception(e)
                raise

            finally:
                metadata.end_time = datetime.now()
                metadata.duration_seconds = (
                    metadata.end_time -
                    metadata.start_time
                ).total_seconds()

                metadata.rows_after = len(current)
                self.history.append(metadata)
                self.logger.info(
                    f"{stage.name} finished "
                    f"in {metadata.duration_seconds:.2f}s"
                )

        return current
