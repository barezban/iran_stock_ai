"""Focused state, configuration, and leakage-boundary selector tests."""

from __future__ import annotations

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

import src.feature_selection.feature_selector as selector_module
from src.core.cache import fingerprint
from src.feature_selection.feature_selector import (
    CorrelationSelector,
    FeatureSelectionPipeline,
    FeatureSelectorConfig,
    MissingValueSelector,
    MutualInformationSelector,
    RankingSelectionTarget,
    SHAPSelector,
    SelectionFitContext,
    XGBoostImportanceSelector,
)


def _training_data(rows: int = 120) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    signal = rng.normal(size=rows)
    trend: np.ndarray = np.arange(rows, dtype=np.float64)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "trend": trend,
            "trend_duplicate": trend,
            "constant": 1.0,
            "too_missing": np.where(np.arange(rows) < rows // 2, np.nan, signal),
        },
        index=pd.date_range("2020-01-01", periods=rows, freq="D"),
    )
    target = pd.Series(
        3.0 * signal + rng.normal(scale=0.05, size=rows),
        index=frame.index,
        name="target",
    )
    return frame, target


def test_configuration_constructs_and_controls_default_pipeline() -> None:
    config = FeatureSelectorConfig(
        verbose=False,
        selector_order=("constant", "missing", "correlation"),
        missing_ratio_threshold=0.40,
        correlation_threshold=0.90,
        correlation_max_rows=2_000,
        correlation_block_size=64,
    )
    pipeline = FeatureSelectionPipeline(config=config)

    assert [selector.selector_key for selector in pipeline.selectors] == [
        "constant",
        "missing",
        "correlation",
    ]
    assert pipeline.selectors[1].threshold == pytest.approx(0.40)
    assert pipeline.selectors[2].threshold == pytest.approx(0.90)
    assert pipeline.selectors[2].max_rows == 2_000
    assert pipeline.selectors[2].block_size == 64


def test_pipeline_records_exact_training_fold_provenance() -> None:
    frame, target = _training_data()
    context = SelectionFitContext(
        fold_id="wf-2024-01",
        partition="train",
        metadata={"validation_starts": "2024-01-01"},
    )
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(verbose=False)
    )

    transformed = pipeline.fit_transform(
        frame,
        target,
        fit_context=context,
    )
    result = pipeline.get_result()
    provenance = result.training_provenance

    assert provenance is not None
    assert provenance.fold_id == "wf-2024-01"
    assert provenance.partition == "train"
    assert provenance.rows == len(frame)
    assert provenance.feature_fingerprint == fingerprint(frame)
    assert provenance.target_fingerprint == fingerprint(target)
    assert provenance.metadata["validation_starts"] == "2024-01-01"
    assert transformed.columns.tolist() == result.selected_features
    assert "constant" in result.removed_features
    assert "too_missing" in result.removed_features
    assert len({"trend", "trend_duplicate"}.intersection(result.selected_features)) == 1


def test_pipeline_refuses_implicit_or_non_training_fit() -> None:
    frame, target = _training_data()
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(verbose=False)
    )

    with pytest.raises(TypeError, match="fit_context is required"):
        pipeline.fit(frame, target)
    with pytest.raises(ValueError, match="partition='train'"):
        pipeline.fit(
            frame,
            target,
            fit_context=SelectionFitContext("wf-1", partition="validation"),
        )


def test_repeated_fit_replaces_all_pipeline_and_selector_state() -> None:
    first = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
    second = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [5.0, 5.0, 5.0]})
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(
            verbose=False,
            selector_order=("constant",),
        )
    )

    pipeline.fit(first, fit_context=SelectionFitContext("fold-1"))
    first_result = pipeline.get_result()
    pipeline.fit(second, fit_context=SelectionFitContext("fold-2"))
    second_result = pipeline.get_result()

    assert first_result.selected_features == ["b"]
    assert second_result.selected_features == ["a"]
    assert second_result.selection_history == ["ConstantFeatureSelector"]
    assert second_result.training_provenance is not None
    assert second_result.training_provenance.fold_id == "fold-2"
    assert "a" not in second_result.removal_reasons


def test_individual_selector_clears_stale_reasons_on_refit() -> None:
    selector = MissingValueSelector(threshold=0.25)
    first = pd.DataFrame({"a": [np.nan, np.nan, 1.0], "b": [1.0, 2.0, 3.0]})
    second = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})

    selector.fit(first)
    assert "a" in selector.removal_reasons
    selector.fit(second)

    assert selector.removal_reasons == {}
    assert selector.get_support().all()


def test_constant_selector_avoids_float32_variance_overflow() -> None:
    frame = pd.DataFrame(
        {
            "large_variable": pd.Series(
                [1.0e30, 2.0e30, 3.0e30], dtype="float32"
            ),
            "constant": pd.Series([1.0, 1.0, 1.0], dtype="float32"),
        }
    )

    selector = selector_module.ConstantFeatureSelector().fit(frame)

    assert selector.get_support().to_dict() == {
        "large_variable": True,
        "constant": False,
    }
    assert np.isfinite(selector.get_feature_scores()["large_variable"])


def test_transform_requires_the_exact_fitted_feature_schema() -> None:
    frame, target = _training_data()
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(verbose=False)
    ).fit(frame, target, fit_context=SelectionFitContext("fold-1"))

    validation = frame.iloc[-20:].copy()
    assert not pipeline.transform(validation).empty
    with pytest.raises(ValueError, match="schema differs"):
        pipeline.transform(validation.loc[:, list(reversed(validation.columns))])


def test_ensemble_runs_through_the_ordinary_pipeline_fit_api() -> None:
    frame, target = _training_data()
    numeric = frame.loc[:, ["signal", "trend", "trend_duplicate"]]
    config = FeatureSelectorConfig(
        verbose=False,
        selector_order=("mutual_information", "ensemble"),
        mutual_information_top_k=2,
        ensemble_weights={"mutual_information": 1.0},
        ensemble_min_score=0.0,
        ensemble_top_k=1,
    )

    pipeline = FeatureSelectionPipeline(config=config).fit(
        numeric,
        target,
        fit_context=SelectionFitContext("fold-ensemble"),
    )
    result = pipeline.get_result()

    assert result.selection_history == [
        "MutualInformationSelector",
        "EnsembleFeatureSelector",
    ]
    assert result.selected_features == ["signal"]
    assert set(result.selector_scores) == {"mutual_information", "ensemble"}


def test_mutual_information_handles_missing_values_and_rejects_index_drift() -> None:
    frame, target = _training_data()
    selector = MutualInformationSelector(top_k=2)

    selector.fit(frame, target)

    assert int(selector.get_support().sum()) == 2
    with pytest.raises(ValueError, match="Target index"):
        selector.fit(frame, target.reset_index(drop=True))


def _ranking_target(rows_per_group: int = 4) -> tuple[pd.DataFrame, RankingSelectionTarget]:
    groups = 5
    rng = np.random.default_rng(8)
    signal = np.tile(np.arange(rows_per_group, dtype=np.float64), groups)
    frame = pd.DataFrame(
        {
            "signal": signal,
            "noise": rng.normal(size=groups * rows_per_group),
        }
    )
    grade = pd.Series(signal.astype("int64"), name="Target_RelevanceGrade")
    continuous = pd.Series(
        signal + rng.normal(scale=0.01, size=len(signal)),
        name="Target_Relevance",
    )
    qid = pd.Series(
        np.repeat(np.arange(groups), rows_per_group), dtype="int64", name="qid"
    )
    return frame, RankingSelectionTarget(continuous, grade, qid)


def test_ranking_target_enforces_query_contract() -> None:
    frame, target = _ranking_target()

    target.validate_for(frame)
    assert target.group_sizes == (4, 4, 4, 4, 4)
    with pytest.raises(ValueError, match="at least two rows"):
        RankingSelectionTarget(
            target.continuous.iloc[:1],
            target.relevance_grade.iloc[:1],
            pd.Series([0], dtype="int64"),
        )
    with pytest.raises(ValueError, match="ordered contiguously"):
        RankingSelectionTarget(
            target.continuous,
            target.relevance_grade,
            target.qid.sort_values(ascending=False, ignore_index=True),
        )


def test_xgboost_importance_uses_ranker_with_daily_qids() -> None:
    xgboost = pytest.importorskip("xgboost")
    frame, target = _ranking_target()
    selector = XGBoostImportanceSelector(
        task="ranking",
        top_k=1,
        n_estimators=3,
        max_depth=2,
        n_jobs=1,
    ).fit(frame, target)

    assert isinstance(selector.model_, xgboost.XGBRanker)
    assert selector.statistics["task"] == "ranking"
    assert selector.statistics["ranking_groups"] == 5
    assert int(selector.get_support().sum()) == 1


def test_shap_importance_uses_the_fitted_ranker() -> None:
    xgboost = pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    frame, target = _ranking_target()
    selector = SHAPSelector(
        task="ranking",
        top_k=1,
        sample_size=len(frame),
        n_estimators=3,
        max_depth=2,
        n_jobs=1,
    ).fit(frame, target)

    assert isinstance(selector.model_, xgboost.XGBRanker)
    assert selector.statistics["task"] == "ranking"
    assert selector.statistics["ranking_groups"] == 5
    assert selector.statistics["model_reused"] is False


def test_pipeline_reuses_xgboost_model_for_shap(monkeypatch) -> None:
    pytest.importorskip("xgboost")
    pytest.importorskip("shap")
    frame, target = _training_data(80)
    frame = frame.loc[:, ["signal", "trend"]]
    estimator_calls: list[str] = []
    original_factory = selector_module._xgboost_estimator

    def tracked_factory(task, **parameters):
        estimator_calls.append(task)
        return original_factory(task, **parameters)

    monkeypatch.setattr(selector_module, "_xgboost_estimator", tracked_factory)
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(
            verbose=False,
            selector_order=(
                "mutual_information",
                "xgboost",
                "shap",
                "ensemble",
            ),
            mutual_information_top_k=2,
            xgb_importance_top_k=2,
            shap_top_k=2,
            ensemble_top_k=1,
            ensemble_min_score=0.0,
            xgb_n_estimators=3,
            xgb_max_depth=1,
            xgb_n_jobs=1,
            shap_sample_size=40,
        )
    ).fit(frame, target, fit_context=SelectionFitContext("shared-tree"))

    xgboost_selector = next(
        selector
        for selector in pipeline.selectors
        if type(selector) is XGBoostImportanceSelector
    )
    shap_selector = next(
        selector for selector in pipeline.selectors if isinstance(selector, SHAPSelector)
    )

    assert estimator_calls == ["regression"]
    assert shap_selector.model_ is xgboost_selector.model_
    assert shap_selector.statistics["model_reused"] is True
    assert shap_selector.statistics["model_training_rows"] == len(frame)
    assert shap_selector.statistics["sample_size"] == 40


def test_correlation_selector_deterministically_keeps_higher_quality_feature() -> None:
    frame = pd.DataFrame(
        {
            "complete": np.arange(20, dtype=float),
            "incomplete": np.r_[np.nan, np.arange(1, 20, dtype=float)],
        }
    )

    selector = CorrelationSelector(threshold=0.90).fit(frame)

    assert selector.get_support().to_dict() == {
        "complete": True,
        "incomplete": False,
    }


def test_pipeline_physically_shrinks_candidates_before_correlation() -> None:
    frame, target = _training_data()
    pipeline = FeatureSelectionPipeline(
        config=FeatureSelectorConfig(
            verbose=False,
            selector_order=("constant", "missing", "correlation"),
            missing_ratio_threshold=0.40,
            correlation_max_rows=None,
        )
    ).fit(frame, target, fit_context=SelectionFitContext("active-columns"))

    statistics = pipeline.get_result().statistics

    assert statistics["ConstantFeatureSelector"]["total_features"] == 5
    assert statistics["MissingValueSelector"]["total_features"] == 4
    assert statistics["CorrelationSelector"]["total_features"] == 3
    assert statistics["CorrelationSelector"]["numeric_features"] == 3


def test_correlation_sampling_is_bounded_deterministic_and_auditable() -> None:
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(rng.normal(size=(2_000, 24)), columns=[f"f{i}" for i in range(24)])
    frame["duplicate"] = frame["f0"]
    first = CorrelationSelector(
        threshold=0.95,
        max_rows=250,
        block_size=7,
    ).fit(frame)
    second = CorrelationSelector(
        threshold=0.95,
        max_rows=250,
        block_size=7,
    ).fit(frame)

    pd.testing.assert_series_equal(first.get_support(), second.get_support())
    assert first.get_feature_scores() == second.get_feature_scores()
    assert first.statistics["available_training_rows"] == 2_000
    assert first.statistics["correlation_training_rows"] == 250
    assert first.statistics["sampling"] == "evenly_spaced"
    assert first.statistics["approximate"] is True


def test_rank_once_matches_spearman_for_complete_columns() -> None:
    values = np.arange(100, dtype=np.float64)
    frame = pd.DataFrame(
        {
            "lower_variance": values,
            "higher_variance": values * 10.0,
            "unrelated": np.random.default_rng(11).normal(size=len(values)),
        }
    )

    selector = CorrelationSelector(
        threshold=0.95,
        max_rows=None,
        block_size=2,
    ).fit(frame)

    assert not selector.get_support()["lower_variance"]
    assert selector.get_support()["higher_variance"]
    assert selector.get_feature_scores()["lower_variance"] == pytest.approx(
        1.0, abs=1e-6
    )


def test_correlation_diagnostics_are_feature_bounded_not_pair_bounded() -> None:
    frame = pd.DataFrame(
        np.random.default_rng(13).normal(size=(200, 80)),
        columns=[f"f{i}" for i in range(80)],
    )

    selector = CorrelationSelector(max_rows=100, block_size=16).fit(frame)

    assert len(selector.get_feature_scores()) == frame.shape[1]
    assert all("|" not in feature for feature in selector.get_feature_scores())
    assert selector.statistics["evaluated_pairs"] <= 80 * 79 // 2


def test_block_size_does_not_change_clear_correlation_decisions() -> None:
    rng = np.random.default_rng(17)
    base = rng.normal(size=(1_000, 12))
    frame = pd.DataFrame(base, columns=[f"f{i}" for i in range(12)])
    frame["f0_duplicate"] = frame["f0"]
    frame["f1_inverse"] = -frame["f1"]

    small = CorrelationSelector(max_rows=500, block_size=1).fit(frame)
    large = CorrelationSelector(max_rows=500, block_size=64).fit(frame)

    pd.testing.assert_series_equal(small.get_support(), large.get_support())


def test_sampled_and_full_correlation_are_stable_for_clear_redundancy() -> None:
    rng = np.random.default_rng(23)
    frame = pd.DataFrame(
        rng.normal(size=(5_000, 30)),
        columns=[f"signal_{i}" for i in range(30)],
    )
    frame["duplicate_0"] = frame["signal_0"]
    frame["duplicate_1"] = frame["signal_1"] * 2.0
    frame["inverse_2"] = -frame["signal_2"]

    full = CorrelationSelector(threshold=0.95, max_rows=None).fit(frame)
    sampled = CorrelationSelector(threshold=0.95, max_rows=500).fit(frame)

    pd.testing.assert_series_equal(full.get_support(), sampled.get_support())


def test_shap_is_an_optional_fit_time_dependency(monkeypatch) -> None:
    frame, target = _training_data(20)
    original_import = importlib.import_module

    def import_without_shap(name: str, package: str | None = None):
        if name == "shap":
            raise ImportError("not installed")
        return original_import(name, package)

    monkeypatch.setattr(selector_module.importlib, "import_module", import_without_shap)

    with pytest.raises(ImportError, match="optional 'shap'"):
        SHAPSelector(n_estimators=2, max_depth=1).fit(frame, target)


def test_shap_import_suppresses_only_tqdm_notebook_warning(monkeypatch) -> None:
    sentinel = object()

    def import_with_warnings(name: str, package: str | None = None):
        assert name == "shap"
        warnings.warn(
            "Using `tqdm.autonotebook.tqdm` in notebook mode. "
            "Use `tqdm.tqdm` instead to force console mode",
            UserWarning,
        )
        warnings.warn("unrelated SHAP warning", RuntimeWarning)
        return sentinel

    monkeypatch.setattr(
        selector_module.importlib, "import_module", import_with_warnings
    )

    with pytest.warns(RuntimeWarning, match="unrelated SHAP warning") as captured:
        loaded = SHAPSelector._load_shap()

    assert loaded is sentinel
    assert len(captured) == 1


@pytest.mark.parametrize(
    "factory",
    [
        lambda: FeatureSelectorConfig(selector_order=("unknown",)),
        lambda: FeatureSelectorConfig(missing_ratio_threshold=1.1),
        lambda: FeatureSelectorConfig(correlation_threshold=1.0),
        lambda: FeatureSelectorConfig(correlation_max_rows=0),
        lambda: FeatureSelectorConfig(correlation_block_size=0),
        lambda: FeatureSelectorConfig(selector_order=("ensemble", "constant")),
        lambda: FeatureSelectorConfig(
            selector_order=("mutual_information", "ensemble"),
            ensemble_weights={"shap": 1.0},
        ),
    ],
)
def test_configuration_rejects_ambiguous_values(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()
