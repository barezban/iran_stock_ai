"""Fit/transform pipeline orchestration with content-addressed caching."""

from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from typing import Any
from uuid import uuid4

from config.logging_config import setup_logger
from config.paths import DEFAULT_PATHS, Paths

from .cache import CacheIdentity, CacheManager
from .dependency import DependencyManager
from .exceptions import CacheCorruptionError, CacheMissError, PipelineNotFittedError
from .metadata import PipelineRunMetadata, StageMetadata
from .stage import PipelineStage


class Pipeline:
    """Ordered pipeline supporting explicit fit and transform lifecycles."""

    def __init__(
        self,
        paths: Paths = DEFAULT_PATHS,
        *,
        max_run_history: int = 100,
    ) -> None:
        if max_run_history <= 0:
            raise ValueError("max_run_history must be positive.")
        self.logger = setup_logger(paths=paths)
        self.cache = CacheManager(paths.cache_data_dir)
        self.stages: list[PipelineStage] = []
        self.history: list[StageMetadata] = []
        self.run_history: list[PipelineRunMetadata] = []
        self.max_run_history = max_run_history

    @property
    def is_fitted(self) -> bool:
        """Return whether every registered stage has been fitted."""
        return bool(self.stages) and all(stage.is_fitted for stage in self.stages)

    def add_stage(self, stage: PipelineStage) -> "Pipeline":
        """Append a stage and return the pipeline for fluent construction."""
        self.stages.append(stage)
        return self

    def fit(self, data: Any) -> "Pipeline":
        """Fit stages sequentially using transformed upstream output."""
        self._execute(data, fit_stages=True, operation="fit")
        return self

    def transform(self, data: Any) -> Any:
        """Transform new data using previously fitted stages."""
        if not self.is_fitted:
            unfitted = [stage.name for stage in self.stages if not stage.is_fitted]
            raise PipelineNotFittedError(
                f"Pipeline must be fitted before transform; unfitted stages: {unfitted}."
            )
        return self._execute(data, fit_stages=False, operation="transform")

    def fit_transform(self, data: Any) -> Any:
        """Fit every stage and return the transformed training data."""
        return self._execute(data, fit_stages=True, operation="fit_transform")

    def run(self, data: Any) -> Any:
        """Run fit-transform initially and transform on subsequent calls.

        New code should prefer the explicit lifecycle methods. This behavior is
        retained for existing pipeline consumers.
        """
        if self.is_fitted:
            return self.transform(data)
        return self.fit_transform(data)

    @property
    def last_run(self) -> PipelineRunMetadata | None:
        """Return metadata for the latest invocation, if any."""
        return self.run_history[-1] if self.run_history else None

    def clear_history(self) -> None:
        """Clear latest-stage and retained run histories."""
        self.history.clear()
        self.run_history.clear()

    @staticmethod
    def _row_count(value: Any) -> int | None:
        try:
            return len(value)
        except (TypeError, AttributeError):
            return None

    def _execute(self, data: Any, *, fit_stages: bool, operation: str) -> Any:
        self.history = []
        run_id = uuid4().hex
        run_started = perf_counter()
        run_metadata = PipelineRunMetadata(
            run_id=run_id,
            operation=operation,
            start_time=datetime.now(UTC),
            input_type=type(data).__name__,
            rows_before=self._row_count(data),
        )
        current = data
        self.logger.info("Starting pipeline run %s (%s)", run_id, operation)

        try:
            DependencyManager.validate(self.stages)
            for stage_index, stage in enumerate(self.stages):
                stage_started = perf_counter()
                metadata = StageMetadata(
                    stage_name=stage.name,
                    run_id=run_id,
                    stage_index=stage_index,
                    rows_before=self._row_count(current),
                    input_type=type(current).__name__,
                    start_time=datetime.now(UTC),
                    operation=operation,
                )
                self.logger.info("%s stage: %s", operation, stage.name)

                try:
                    if fit_stages:
                        stage.mark_unfitted()
                        self._fit_stage(stage, current)
                        stage.mark_fitted()
                        metadata.fitted = True

                    current = self._transform_stage(stage, current, metadata)
                    metadata.success = True
                except Exception as error:
                    metadata.error_type = type(error).__name__
                    metadata.message = str(error)
                    self.logger.exception("Stage %s failed", stage.name)
                    raise
                finally:
                    metadata.end_time = datetime.now(UTC)
                    metadata.duration_seconds = perf_counter() - stage_started
                    metadata.rows_after = self._row_count(current)
                    metadata.output_type = type(current).__name__
                    self.history.append(metadata)
                    log_method = self.logger.info if metadata.success else self.logger.error
                    log_method(
                        "%s finished (success=%s, %.3fs)",
                        stage.name,
                        metadata.success,
                        metadata.duration_seconds,
                    )
            run_metadata.success = True
            return current
        except Exception as error:
            run_metadata.error_type = type(error).__name__
            run_metadata.message = str(error)
            raise
        finally:
            run_metadata.end_time = datetime.now(UTC)
            run_metadata.duration_seconds = perf_counter() - run_started
            run_metadata.rows_after = self._row_count(current)
            run_metadata.output_type = type(current).__name__
            run_metadata.stages = tuple(self.history)
            self.run_history.append(run_metadata)
            if len(self.run_history) > self.max_run_history:
                del self.run_history[:-self.max_run_history]
            log_method = self.logger.info if run_metadata.success else self.logger.error
            log_method(
                "Pipeline run %s finished (success=%s, %.3fs)",
                run_id,
                run_metadata.success,
                run_metadata.duration_seconds,
            )

    def _transform_stage(
        self,
        stage: PipelineStage,
        data: Any,
        metadata: StageMetadata,
    ) -> Any:
        if not stage.cache_enabled:
            return self._invoke_transform(stage, data)

        identity = self._cache_identity(stage, data)
        metadata.cache_identity = identity.digest
        metadata.cache_namespace = identity.namespace
        metadata.cache_name = identity.name
        metadata.cache_version = identity.version
        try:
            result = self.cache.load(identity)
        except CacheMissError:
            metadata.cache_status = "miss"
            result = self._invoke_transform(stage, data)
            self.cache.save(identity, result)
        except CacheCorruptionError as error:
            metadata.cache_status = "regenerated"
            metadata.message = str(error)
            self.logger.warning(
                "Invalid cache for %s (%s); regenerating.",
                stage.name,
                identity.digest,
            )
            self.cache.invalidate(identity)
            result = self._invoke_transform(stage, data)
            self.cache.save(identity, result)
        else:
            metadata.cached = True
            metadata.cache_status = "hit"
        return result

    def _fit_stage(self, stage: PipelineStage, data: Any) -> None:
        """Fit one stage; subclasses may supply a domain runtime context."""
        stage.fit(data)

    def _invoke_transform(self, stage: PipelineStage, data: Any) -> Any:
        """Invoke one transform; subclasses may adapt the stage call contract."""
        return stage.transform(data)

    def _cache_identity(
        self,
        stage: PipelineStage,
        data: Any,
    ) -> CacheIdentity:
        """Return the cache identity used for one stage invocation."""
        return stage.cache_identity(data)
