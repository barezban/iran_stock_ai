"""
Feature Engineering Package

Every feature generator should inherit from BaseFeatureGenerator
and be registered using FeatureRegistry.

Typical usage
-------------
from src.features.pipeline import FeaturePipeline
from src.features.price_action import PriceActionFeatures

pipeline = FeaturePipeline()
pipeline.add(PriceActionFeatures())

df = pipeline.transform(df)
"""

from .base import (
    BaseFeatureGenerator,
    FeatureContext,
    FeatureMetadata,
    FeatureSet,
)
from .causality import (
    TemporalLeakageError,
    assert_prefix_invariant,
    confirmed_pivot,
    decayed_event_strength,
)
from .configuration import SUPPORTED_FLOAT_DTYPES

from .registry import FeatureRegistry
from .pipeline import (
    FeaturePipeline,
    FeaturePipelineConfig,
    FeaturePipelineReport,
    FeatureStageResult,
)
from .universe_pipeline import (
    SymbolFeatureFailure,
    UniverseFeatureConfig,
    UniverseFeatureGenerationError,
    UniverseFeaturePipeline,
    UniverseFeatureReport,
    UniverseFeatureResult,
)
from .cross_sectional_pipeline import (
    CrossSectionalFeaturePipeline,
    PanelSymbolInput,
    PanelUniverseInput,
)
