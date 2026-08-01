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
)

from .registry import FeatureRegistry
from .pipeline import FeaturePipeline