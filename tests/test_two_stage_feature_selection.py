"""Focused contracts for explicit unsupervised and supervised selection stages."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_selection import (
    FeatureSelectorConfig,
    SelectionFitContext,
    SHAPSelector,
    SupervisedFeatureSelectorConfig,
    UnsupervisedFeatureSelectionConfig,
    UnsupervisedFeatureSelectionPipeline,
    XGBoostImportanceSelector,
)


def test_unsupervised_pipeline_filters_without_a_target() -> None:
    rows = 80
    signal = np.arange(rows, dtype=np.float64)
    frame = pd.DataFrame(
        {
            "Signal": signal,
            "Duplicate": signal,
            "Constant": np.ones(rows),
            "LowVariance": 1.0 + np.arange(rows) * 1e-9,
            "Correlated": signal * 2.0,
            "Missing": [np.nan] * 60 + list(range(20)),
            "Noise": np.sin(np.arange(rows)),
        },
        index=pd.date_range("2024-01-01", periods=rows),
    )
    pipeline = UnsupervisedFeatureSelectionPipeline(
        UnsupervisedFeatureSelectionConfig(
            missing_ratio_threshold=0.30,
            low_variance_threshold=1e-12,
            verbose=False,
        )
    ).fit(
        frame,
        fit_context=SelectionFitContext(fold_id="training-window-0"),
    )

    result = pipeline.get_result()
    assert "Missing" not in result.selected_features
    assert "Duplicate" not in result.selected_features
    assert "Constant" not in result.selected_features
    assert "LowVariance" not in result.selected_features
    assert len({"Signal", "Correlated"}.intersection(result.selected_features)) == 1
    assert "Noise" in result.selected_features
    assert result.training_provenance is not None
    assert result.training_provenance.target_fingerprint == ""

    for width in (1, 3):
        calls = []
        def read(names):
            calls.append(names)
            return frame.loc[:, names]

        from dataclasses import replace
        blocked = UnsupervisedFeatureSelectionPipeline(
            replace(pipeline.config, statistics_block_size=width)
        ).fit_blocks(tuple(frame), read, fit_context=SelectionFitContext(fold_id="training-window-0")).get_result()
        assert blocked.selected_features == result.selected_features
        assert blocked.removal_reasons == result.removal_reasons
        assert blocked.selector_scores == result.selector_scores
        assert blocked.statistics == result.statistics
        assert all(len(names) <= width for names in calls[:-1])
        assert calls[-1] == ("Signal", "Correlated", "Noise")


def test_stage_configs_reject_selectors_owned_by_the_other_stage() -> None:
    with pytest.raises(ValueError, match="Unsupported unsupervised"):
        UnsupervisedFeatureSelectionConfig(selector_order=("missing", "xgboost"))
    with pytest.raises(ValueError, match="Unknown feature selectors|Unsupported supervised"):
        SupervisedFeatureSelectorConfig(
            selector_order=("constant", "mutual_information", "xgboost", "shap")
        )


def test_selection_model_defaults_use_the_lightweight_profile() -> None:
    legacy = FeatureSelectorConfig()
    supervised = SupervisedFeatureSelectorConfig()
    xgboost = XGBoostImportanceSelector()
    shap = SHAPSelector()

    for config in (legacy, supervised):
        assert config.xgb_n_estimators == 120
        assert config.xgb_max_depth == 4
        assert config.shap_sample_size == 2_000
    assert xgboost.n_estimators == 120
    assert xgboost.max_depth == 4
    assert shap.n_estimators == 120
    assert shap.max_depth == 4
    assert shap.sample_size == 2_000
