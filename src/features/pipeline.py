"""Core-backed single-stock feature generation and cache orchestration."""

from __future__ import annotations
from .progress import generator_plan, generator_event

import logging
from dataclasses import dataclass
from typing import Any, Self, cast

import numpy as np
import pandas as pd
from pandas.api.types import is_float_dtype

from config.feature_registry import FeatureSettings
from config.paths import Paths
from config.settings import DEFAULT_SETTINGS, Settings
from src.core.cache import CacheIdentity, fingerprint
from src.core.dependency import DependencyManager
from src.core.exceptions import DataValidationError, FeatureGenerationError
from src.core.metadata import StageMetadata
from src.core.ohlc_validation import (
    VALIDATED_OHLC_FRAME_CACHE_KEY,
    ValidatedOHLCFrameEntry,
    validate_ohlc_frame,
)
from src.core.pipeline import Pipeline
from src.core.stage import PipelineStage

from .base import BaseFeatureGenerator, FeatureContext, FeatureSet
from .registry import FeatureRegistry


@dataclass(frozen=True, slots=True)
class FeaturePipelineConfig:
    """Persistent-cache selection for a feature pipeline.

    DataFrame ownership is handled automatically: generators configured to copy
    their input receive the current frame directly, while explicitly in-place
    generators receive one pipeline-owned defensive copy.
    """

    cached_generators: tuple[str, ...] = ()
    copy_on_write: bool = True
    batch_feature_assembly: bool = True

    def __post_init__(self) -> None:
        names = tuple(name.strip() for name in self.cached_generators)
        if any(not name for name in names):
            raise ValueError("cached_generators must contain non-blank names.")
        if len(set(names)) != len(names):
            raise ValueError("cached_generators cannot contain duplicates.")
        if not isinstance(self.copy_on_write, bool):
            raise TypeError("copy_on_write must be bool.")
        if not isinstance(self.batch_feature_assembly, bool):
            raise TypeError("batch_feature_assembly must be bool.")
        object.__setattr__(self, "cached_generators", names)


@dataclass(frozen=True, slots=True)
class FeatureStageResult:
    """Auditable output and core execution state for one generator."""

    generator_name: str
    category: str
    dependencies: tuple[str, ...]
    generated_features: tuple[str, ...]
    rows: int
    duration_seconds: float
    success: bool = True
    cached: bool = False
    cache_status: str = "disabled"
    cache_identity: str = ""
    error_type: str = ""
    message: str = ""


@dataclass(frozen=True, slots=True)
class FeaturePipelineReport:
    """Summary of the latest pipeline execution, including partial failures."""

    success: bool
    rows: int
    source_columns: tuple[str, ...]
    output_columns: tuple[str, ...]
    stages: tuple[FeatureStageResult, ...]
    run_id: str = ""
    operation: str = "transform"
    duration_seconds: float = 0.0
    error_type: str = ""
    message: str = ""


class FeaturePipeline(Pipeline):
    """Generate one stock's features through the shared core pipeline.

    The pipeline uses the production ``CacheManager`` and core run metadata.
    Generators may only append aligned columns. Context values affecting output
    belong in :attr:`FeatureContext.identity` and therefore participate in the
    cache key.

    For compatibility, calling :meth:`transform` on a fresh pipeline fits its
    stateless generators once before transforming them.
    """

    def __init__(
        self,
        context: FeatureContext | None = None,
        logger: logging.Logger | None = None,
        feature_settings: FeatureSettings | None = None,
        *,
        settings: Settings = DEFAULT_SETTINGS,
        paths: Paths | None = None,
        config: FeaturePipelineConfig | None = None,
        max_run_history: int = 100,
    ) -> None:
        if not isinstance(settings, Settings):
            raise TypeError("settings must be Settings.")
        selected_features = feature_settings or settings.features
        if not isinstance(selected_features, FeatureSettings):
            raise TypeError("feature_settings must be FeatureSettings.")
        if context is not None and not isinstance(context, FeatureContext):
            raise TypeError("context must be FeatureContext when provided.")
        if config is not None and not isinstance(config, FeaturePipelineConfig):
            raise TypeError("config must be FeaturePipelineConfig when provided.")

        super().__init__(
            paths=paths or settings.paths,
            max_run_history=max_run_history,
        )
        if logger is not None:
            self.logger = logger
        self.settings = settings
        self.config = config or FeaturePipelineConfig()
        self.registry = FeatureRegistry(settings=selected_features)
        self.context = context if context is not None else FeatureContext()
        self.last_report: FeaturePipelineReport | None = None
        self._generated_by_stage: dict[str, tuple[str, ...]] = {}
        self._current_output: pd.DataFrame | None = None
        self._context_fingerprint = ""

    def add_stage(self, stage: PipelineStage) -> Self:
        """Add a typed feature generator through the core pipeline API."""
        if not isinstance(stage, BaseFeatureGenerator):
            raise TypeError("Feature pipeline stages must be feature generators.")
        self.add(stage)
        return self

    def add(self, feature: BaseFeatureGenerator) -> bool:
        """Register an enabled generator and return whether it was accepted."""
        if not isinstance(feature, BaseFeatureGenerator):
            raise TypeError("feature must inherit BaseFeatureGenerator.")
        if feature.category == "cross_sectional":
            raise TypeError(
                "Cross-sectional generators require CrossSectionalFeaturePipeline."
            )
        accepted = self.registry.register(feature)
        if accepted:
            if feature.name in self.config.cached_generators:
                feature.cache_enabled = True
            Pipeline.add_stage(self, feature)
        return accepted

    def remove(self, name: str) -> None:
        """Remove a generator from both the registry and core stage sequence."""
        self.registry.unregister(name)
        self.stages[:] = [stage for stage in self.stages if stage.name != name]

    def clear(self) -> None:
        """Remove generators and all retained execution metadata."""
        self.registry.clear()
        self.stages.clear()
        self.clear_history()
        self.last_report = None
        self._generated_by_stage.clear()
        self._current_output = None

    def fit(self, df: pd.DataFrame) -> Self:
        """Fit all generators using sequential upstream feature output."""
        self._execute_features(df, fit_stages=True, operation="fit")
        return self

    def transform(self, df: pd.DataFrame) -> FeatureSet:
        """Generate a validated feature set, using core caching when enabled."""
        return self._execute_features(
            df,
            fit_stages=not self.is_fitted,
            operation="transform",
        )

    def fit_transform(self, df: pd.DataFrame) -> FeatureSet:
        """Fit generators and return their validated feature set."""
        return self._execute_features(df, fit_stages=True, operation="fit_transform")

    def run(self, df: pd.DataFrame) -> FeatureSet:
        """Transform with the feature pipeline's compatibility lifecycle."""
        return self.transform(df)

    def _execute_features(
        self,
        df: pd.DataFrame,
        *,
        fit_stages: bool,
        operation: str,
    ) -> FeatureSet:
        self.context.cache.pop(VALIDATED_OHLC_FRAME_CACHE_KEY, None)
        generators = tuple(self.registry)
        generator_plan(len(generators))
        require_ohlc = not generators or any(
            generator._configuration is not None
            and generator.category != "cross_sectional"
            for generator in generators
        )
        validated_ohlc = FeaturePipeline._validate(
            df,
            validate_ohlc=require_ohlc,
            require_ohlc_columns=not (
                generators
                and all(
                    generator.category == "cross_sectional"
                    for generator in generators
                )
            ),
        )
        if validated_ohlc is not None:
            self.context.cache[VALIDATED_OHLC_FRAME_CACHE_KEY] = validated_ohlc
        source_columns = tuple(str(column) for column in df.columns)
        self._validate_setup(generators, df, source_columns, operation)
        self._generated_by_stage = {}
        if self.config.copy_on_write:
            pd.options.mode.copy_on_write = True
            working = df.copy(deep=False)
        else:
            working = df
        self._current_output = working
        previous_ownership = self.context._pipeline_owns_dataframe
        previous_ohlc_validation = self.context._pipeline_validated_ohlc
        self._context_fingerprint = (
            fingerprint(self.context.identity)
            if any(generator.cache_enabled for generator in generators)
            else ""
        )
        for generator in generators:
            generator.feature_names.clear()

        result: object | None = None
        caught: Exception | None = None
        try:
            self.context._pipeline_owns_dataframe = self.config.copy_on_write
            self.context._pipeline_validated_ohlc = validated_ohlc is not None
            result = Pipeline._execute(
                self,
                working,
                fit_stages=fit_stages,
                operation=operation,
            )
            if not isinstance(result, pd.DataFrame):
                raise FeatureGenerationError(
                    "Feature pipeline returned a non-DataFrame result."
                )
            feature_set = self._build_feature_set(result, source_columns)
            return feature_set
        except Exception as error:
            caught = error
            raise
        finally:
            self.context._pipeline_owns_dataframe = previous_ownership
            self.context._pipeline_validated_ohlc = previous_ohlc_validation
            self.last_report = self._build_report(
                source_columns=source_columns,
                operation=operation,
                fallback_error=caught,
            )

    def _validate_setup(
        self,
        generators: tuple[BaseFeatureGenerator, ...],
        df: pd.DataFrame,
        source_columns: tuple[str, ...],
        operation: str,
    ) -> None:
        try:
            if not generators:
                raise FeatureGenerationError(
                    "FeaturePipeline requires at least one enabled generator."
                )
            configured = set(self.config.cached_generators)
            missing_cached = configured.difference(
                generator.name for generator in generators
            )
            if missing_cached:
                raise FeatureGenerationError(
                    "Configured cached generators are not registered: "
                    f"{sorted(missing_cached)}."
                )
            DependencyManager.validate(generators)
            for generator in generators:
                generator.validate_context(self.context)
        except Exception as error:
            self.last_report = FeaturePipelineReport(
                success=False,
                rows=len(df),
                source_columns=source_columns,
                output_columns=source_columns,
                stages=(),
                operation=operation,
                error_type=type(error).__name__,
                message=str(error),
            )
            raise

    def _fit_stage(self, stage: PipelineStage, data: Any) -> None:
        generator_event(stage.name)
        generator = self._require_generator(stage)
        if not isinstance(data, pd.DataFrame):
            raise FeatureGenerationError(
                "A feature stage received non-DataFrame input."
            )
        generator.fit(data, self.context)

    def _invoke_transform(self, stage: PipelineStage, data: Any) -> pd.DataFrame:
        generator = self._require_generator(stage)
        if not isinstance(data, pd.DataFrame):
            raise FeatureGenerationError(
                "A feature stage received non-DataFrame input."
            )
        try:
            # Production generators with ``copy=True`` already take ownership
            # by copying once inside ``transform``. A generator explicitly
            # configured for in-place operation instead receives one defensive
            # pipeline copy, preserving the caller and the previous stage for
            # contract validation without duplicating every normal stage.
            if self.config.copy_on_write:
                generator_input = data.copy(deep=False)
            else:
                generator_input = data if generator.copy_input else data.copy(deep=True)
            if self.config.batch_feature_assembly and generator.batch_feature_assembly:
                generator.begin_feature_batch(generator_input)
            output = generator.transform(generator_input, self.context)
            if isinstance(output, pd.DataFrame):
                output = generator.flush_feature_batch(output)
            return self._accept_output(generator, data, output)
        except FeatureGenerationError:
            generator.discard_feature_batch(generator_input)
            raise
        except Exception as cause:
            generator.discard_feature_batch(generator_input)
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} failed: {cause}"
            ) from cause

    def _transform_stage(
        self,
        stage: PipelineStage,
        data: Any,
        metadata: StageMetadata,
    ) -> pd.DataFrame:
        if not isinstance(data, pd.DataFrame):
            raise FeatureGenerationError(
                "A feature stage received non-DataFrame input."
            )
        generator_event(stage.name)
        result = Pipeline._transform_stage(self, stage, data, metadata)
        if metadata.cached:
            result = self._accept_output(
                self._require_generator(stage),
                data,
                result,
            )
        generator_event(stage.name, finished=True, cached=metadata.cached)
        return cast(pd.DataFrame, result)

    def _cache_identity(
        self,
        stage: PipelineStage,
        data: Any,
    ) -> CacheIdentity:
        generator = self._require_generator(stage)
        return CacheIdentity.create(
            namespace="feature_generator",
            name=generator.name,
            version=generator.cache_version,
            input_data=data,
            config={
                "stage": generator.cache_parameters(),
                "context": self._context_fingerprint,
            },
        )

    def _accept_output(
        self,
        generator: BaseFeatureGenerator,
        before: pd.DataFrame,
        output: object,
    ) -> pd.DataFrame:
        new_columns = self._validate_output(generator, before, output)
        accepted = cast(pd.DataFrame, output)
        accepted.attrs.update(before.attrs)
        if generator.output_dtype is not None:
            dtype = np.dtype(generator.output_dtype)
            conversions = {
                column: dtype
                for column in new_columns
                if is_float_dtype(accepted[column].dtype)
                and accepted[column].dtype != dtype
            }
            if conversions:
                accepted = accepted.astype(conversions, copy=False)
        generator.feature_names[:] = list(new_columns)
        self._generated_by_stage[generator.name] = new_columns
        self._current_output = accepted
        return accepted

    def _build_feature_set(
        self,
        dataframe: pd.DataFrame,
        source_columns: tuple[str, ...],
    ) -> FeatureSet:
        feature_set = FeatureSet(
            dataframe=dataframe,
            metadata={
                "source_columns": source_columns,
                "generator_order": tuple(self._generated_by_stage),
                "core_run": self.last_run,
            },
        )
        for generator in self.registry:
            columns = self._generated_by_stage.get(generator.name, ())
            if columns:
                feature_set.add_feature_group(
                    generator.category,
                    columns,
                    owner_name=generator.name,
                )
        feature_set.metadata["stage_results"] = self._stage_results()
        return feature_set

    def _stage_results(self) -> tuple[FeatureStageResult, ...]:
        results: list[FeatureStageResult] = []
        for metadata in self.history:
            generator = self.registry.get(metadata.stage_name)
            results.append(
                FeatureStageResult(
                    generator_name=generator.name,
                    category=generator.category,
                    dependencies=tuple(generator.dependencies),
                    generated_features=self._generated_by_stage.get(generator.name, ()),
                    rows=metadata.rows_after or 0,
                    duration_seconds=metadata.duration_seconds,
                    success=metadata.success,
                    cached=metadata.cached,
                    cache_status=metadata.cache_status,
                    cache_identity=metadata.cache_identity,
                    error_type=metadata.error_type,
                    message=metadata.message,
                )
            )
        return tuple(results)

    def _build_report(
        self,
        *,
        source_columns: tuple[str, ...],
        operation: str,
        fallback_error: Exception | None,
    ) -> FeaturePipelineReport:
        run = self.last_run
        output = self._current_output
        error_type = run.error_type if run is not None else ""
        message = run.message if run is not None else ""
        if fallback_error is not None and not error_type:
            error_type = type(fallback_error).__name__
            message = str(fallback_error)
        return FeaturePipelineReport(
            success=bool(run and run.success and fallback_error is None),
            rows=len(output) if output is not None else 0,
            source_columns=source_columns,
            output_columns=(
                tuple(str(column) for column in output.columns)
                if output is not None
                else source_columns
            ),
            stages=self._stage_results(),
            run_id=run.run_id if run is not None else "",
            operation=run.operation if run is not None else operation,
            duration_seconds=run.duration_seconds if run is not None else 0.0,
            error_type=error_type,
            message=message,
        )

    @staticmethod
    def _require_generator(stage: PipelineStage) -> BaseFeatureGenerator:
        if not isinstance(stage, BaseFeatureGenerator):
            raise TypeError("Feature pipeline contains a non-feature stage.")
        return stage

    @staticmethod
    def _validate_output(
        generator: BaseFeatureGenerator,
        before: pd.DataFrame,
        output: object,
    ) -> tuple[str, ...]:
        if not isinstance(output, pd.DataFrame):
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} returned "
                f"{type(output).__name__}, expected DataFrame."
            )
        if not output.columns.is_unique:
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} returned duplicate columns."
            )
        if not output.index.equals(before.index):
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} changed the input index."
            )
        before_columns = tuple(before.columns)
        removed = [column for column in before_columns if column not in output]
        if removed:
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} removed columns: {removed}."
            )
        if tuple(output.columns[: len(before_columns)]) != before_columns:
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} reordered existing columns."
            )
        modified = [
            column
            for column in before_columns
            if not before[column].equals(output[column])
        ]
        if modified:
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} modified existing columns: "
                f"{modified}."
            )
        raw_new_columns = tuple(output.columns[len(before_columns) :])
        if any(
            not isinstance(column, str)
            or not column.strip()
            or column != column.strip()
            for column in raw_new_columns
        ):
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} returned non-string or "
                "blank feature names."
            )
        new_columns = cast(tuple[str, ...], raw_new_columns)
        if not new_columns:
            raise FeatureGenerationError(
                f"Feature generator {generator.name!r} produced no features."
            )
        return new_columns

    @property
    def feature_generators(self) -> list[str]:
        return self.registry.list_features()

    @property
    def total_feature_groups(self) -> int:
        return len(self.registry)

    @staticmethod
    def _validate(
        df: pd.DataFrame,
        *,
        validate_ohlc: bool = True,
        require_ohlc_columns: bool = True,
    ) -> ValidatedOHLCFrameEntry | None:
        BaseFeatureGenerator._validate_frame_contract(df)
        if not validate_ohlc:
            if require_ohlc_columns:
                required = ("Open", "High", "Low", "Close")
                missing = [column for column in required if column not in df]
                if missing:
                    raise FeatureGenerationError(
                        "Invalid OHLC feature input: Missing required OHLC "
                        f"columns: {missing}."
                    )
            return None
        try:
            return validate_ohlc_frame(df)
        except DataValidationError as cause:
            raise FeatureGenerationError(
                f"Invalid OHLC feature input: {cause}"
            ) from cause
