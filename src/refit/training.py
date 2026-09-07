"""Production estimator refitting over mature canonical observations."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from config.paths import DEFAULT_PATHS, Paths
from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError, ModelTrainingError
from src.core.provenance import configuration_fingerprint
from src.models.classification import (
    BinaryXGBoostClassifierAdapter,
    CalibratedBinaryClassifier,
    IsotonicCalibrationModel,
)
from src.models.quantile import JointQuantileXGBoostAdapter
from src.models.ranking import XGBoostNDCGRankerAdapter

from src.models.contracts import ModelFamily
from .calibration_split import TemporalClassifierCalibrationSplitter
from .calibration_split import TemporalCalibrationSplit
from .configuration import ProductionRefitConfig
from .contracts import ProductionTrainingSpec
from .observations import ProductionObservationSet
from .persistence import ProductionModelArtifactWriter
from .training_contracts import ProductionModelFitReport, ProductionModelFitResult


def _validate_common(
    config: ProductionRefitConfig,
    specification: ProductionTrainingSpec,
    observations: ProductionObservationSet,
    family: ModelFamily,
    code_version: str,
) -> Mapping[str, object]:
    if not isinstance(specification, ProductionTrainingSpec):
        raise TypeError("specification must be ProductionTrainingSpec.")
    if not isinstance(observations, ProductionObservationSet):
        raise TypeError("observations must be ProductionObservationSet.")
    if not isinstance(code_version, str) or not code_version.strip():
        raise ValueError("code_version must be non-blank.")
    if specification.key.family is not family or observations.key != specification.key:
        raise ValueError("Production specification/observations have the wrong family.")
    if (
        observations.refit_key != specification.refit_key
        or observations.feature_schema != specification.feature_schema
        or observations.feature_reference != specification.feature_reference
        or observations.target_reference != specification.target_reference
        or observations.model_target_name != specification.model_target_name
        or observations.training_cutoff != specification.training_cutoff
        or tuple(observations.X.columns) != specification.feature_schema.feature_columns
    ):
        raise ArtifactContractError(
            "Production specification and mature observations are disconnected."
        )
    if specification.configuration_fingerprint != configuration_fingerprint(config):
        raise ArtifactContractError(
            "Production specification configuration differs from the refitter."
        )
    parameters = dict(specification.parameter_set.parameters)
    if "early_stopping_rounds" in parameters:
        raise ArtifactContractError(
            "Production fits must use fixed rounds without early stopping."
        )
    rounds = parameters.get("n_estimators")
    if not isinstance(rounds, int) or isinstance(rounds, bool) or rounds <= 0:
        raise ArtifactContractError(
            "Production n_estimators must be fixed and positive."
        )
    return parameters


def _report(
    specification: ProductionTrainingSpec,
    observations: ProductionObservationSet,
    adapter,
    *,
    base_rows: int,
    calibration_rows: int = 0,
    calibration_split_fingerprint: str | None = None,
    calibration_observation_fingerprint: str | None = None,
    calibrator_fingerprint: str | None = None,
    base_training_end: pd.Timestamp | None = None,
    calibration_start: pd.Timestamp | None = None,
    calibration_end: pd.Timestamp | None = None,
    ranking_groups: int = 0,
    ranking_group_fingerprint: str | None = None,
) -> ProductionModelFitReport:
    if adapter.last_fit_report is None:
        raise ModelTrainingError("Production XGBoost fit produced no report.")
    return ProductionModelFitReport(
        key=specification.key,
        fit=adapter.last_fit_report,
        observation_fingerprint=observations.data_fingerprint,
        training_spec_fingerprint=specification.data_fingerprint,
        parameter_fingerprint=specification.parameter_set.data_fingerprint,
        selected_parameters=specification.parameter_set.parameters,
        feature_schema_fingerprint=specification.feature_schema.data_fingerprint,
        training_start=pd.Timestamp(observations.dates.min()),
        training_cutoff=observations.training_cutoff,
        mature_rows=len(observations),
        base_training_rows=base_rows,
        calibration_rows=calibration_rows,
        calibration_split_fingerprint=calibration_split_fingerprint,
        calibration_observation_fingerprint=calibration_observation_fingerprint,
        calibrator_fingerprint=calibrator_fingerprint,
        base_training_end=base_training_end,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        ranking_groups=ranking_groups,
        ranking_group_fingerprint=ranking_group_fingerprint,
    )


class ProductionQuantileRefitter:
    """Fit one joint Q10/Q50/Q90 estimator on every mature observation."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        artifact_writer: ProductionModelArtifactWriter | None = None,
    ) -> None:
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        self.writer = artifact_writer or ProductionModelArtifactWriter(paths)

    def refit(
        self,
        specification: ProductionTrainingSpec,
        observations: ProductionObservationSet,
        *,
        code_version: str,
    ) -> ProductionModelFitResult:
        parameters = _validate_common(
            self.config,
            specification,
            observations,
            ModelFamily.QUANTILE,
            code_version,
        )
        adapter = JointQuantileXGBoostAdapter(
            specification.key,
            parameters,
            crossing_policy=self.config.model.quantile.crossing_policy,
        )
        adapter.fit(
            observations.X,
            observations.y,
            sample_weight=observations.sample_weight,
        )
        prediction = adapter.predict_quantiles(observations.X)
        if prediction.values.shape != (
            len(observations),
            len(specification.key.quantiles),
        ):
            raise ModelTrainingError("Production quantile output shape is invalid.")
        report = _report(
            specification,
            observations,
            adapter,
            base_rows=len(observations),
        )
        return self.writer.write(
            adapter,
            specification,
            report,
            code_version=code_version.strip(),
        )


class ProductionClassifierRefitter:
    """Fit a base classifier before the reserved temporal calibration interval."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        splitter: TemporalClassifierCalibrationSplitter | None = None,
        artifact_writer: ProductionModelArtifactWriter | None = None,
    ) -> None:
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        self.splitter = splitter or TemporalClassifierCalibrationSplitter(self.config)
        self.writer = artifact_writer or ProductionModelArtifactWriter(paths)

    def refit(
        self,
        specification: ProductionTrainingSpec,
        observations: ProductionObservationSet,
        *,
        code_version: str,
        calibration_split: TemporalCalibrationSplit | None = None,
    ) -> ProductionModelFitResult:
        parameters = _validate_common(
            self.config,
            specification,
            observations,
            ModelFamily.CLASSIFICATION,
            code_version,
        )
        split = calibration_split or self.splitter.split(
            observations.classifier_frame(),
            specification.key,
        )
        self._validate_calibration_split(split, specification, observations)
        base = split.base_estimator.observations
        calibration = split.calibration.observations
        feature_columns = specification.feature_schema.feature_columns
        base_target = self._binary(base[specification.model_target_name])
        calibration_target = self._binary(calibration[specification.model_target_name])
        base_weight = self._training_weight(
            base_target,
            base["sample_weight"],
        )
        adapter = BinaryXGBoostClassifierAdapter(specification.key, parameters)
        adapter.fit(
            base.loc[:, feature_columns],
            base_target,
            sample_weight=base_weight,
        )
        raw_calibration = adapter.predict_probability(
            calibration.loc[:, feature_columns]
        )
        calibrator = IsotonicCalibrationModel.fit(
            raw_calibration,
            calibration_target,
            model_key=specification.key,
            source_validation_fingerprint=(split.calibration.observation_fingerprint),
            config=self.config.model.classifier.calibration,
        )
        model = CalibratedBinaryClassifier(adapter, calibrator)
        calibrated = model.predict_probability(calibration.loc[:, feature_columns])
        repeated = model.predict_probability(calibration.loc[:, feature_columns])
        if (
            calibrated.shape != (len(calibration),)
            or not np.isfinite(calibrated).all()
            or ((calibrated < 0.0) | (calibrated > 1.0)).any()
            or not np.array_equal(calibrated, repeated)
            or not np.array_equal(calibrated, calibrator.predict(raw_calibration))
        ):
            raise ModelTrainingError(
                "Production calibrated probabilities are not reproducible."
            )
        report = _report(
            specification,
            observations,
            adapter,
            base_rows=len(base),
            calibration_rows=len(calibration),
            calibration_split_fingerprint=split.data_fingerprint,
            calibration_observation_fingerprint=(
                split.calibration.observation_fingerprint
            ),
            calibrator_fingerprint=calibrator.data_fingerprint,
            base_training_end=split.base_estimator.end_date,
            calibration_start=split.calibration.start_date,
            calibration_end=split.calibration.end_date,
        )
        return self.writer.write(
            adapter,
            specification,
            report,
            code_version=code_version.strip(),
            calibrator=calibrator,
        )

    @staticmethod
    def _binary(value: pd.Series) -> pd.Series:
        numeric = value.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(numeric).all() or not np.isin(numeric, (0.0, 1.0)).all():
            raise ModelTrainingError("Production classifier labels must be binary.")
        return pd.Series(
            numeric.astype(np.int8),
            index=value.index,
            name=value.name,
        )

    def _training_weight(
        self,
        target: pd.Series,
        recency_weight: pd.Series,
    ) -> pd.Series:
        classes = target.value_counts().reindex([0, 1], fill_value=0)
        if (classes == 0).any():
            raise ModelTrainingError("Base classifier fit requires both classes.")
        values = recency_weight.to_numpy(dtype=np.float64, copy=True)
        if self.config.model.classifier.class_weight_policy == "balanced":
            factors = np.where(
                target.to_numpy(dtype=np.int8) == 1,
                len(target) / (2.0 * int(classes.loc[1])),
                len(target) / (2.0 * int(classes.loc[0])),
            )
            values *= factors
        if not np.isfinite(values).all() or (values <= 0.0).any():
            raise ModelTrainingError("Production classifier weights are invalid.")
        return pd.Series(values, index=target.index, name="sample_weight")

    def _validate_calibration_split(
        self,
        split,
        specification: ProductionTrainingSpec,
        observations: ProductionObservationSet,
    ) -> None:
        if (
            split.key != specification.key
            or split.mature_rows != len(observations)
            or split.input_rows != len(observations)
            or split.unavailable_rows != 0
            or len(split.base_estimator.observations)
            + len(split.calibration.observations)
            != len(observations)
            or split.configuration_fingerprint
            != configuration_fingerprint(self.config.calibration_split)
        ):
            raise ArtifactContractError(
                "Classifier calibration split differs from mature observations."
            )


class ProductionRankerRefitter:
    """Fit one strict complete-date rank:ndcg model on all mature daily groups."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        artifact_writer: ProductionModelArtifactWriter | None = None,
    ) -> None:
        self.config = config or ProductionRefitConfig()
        if not isinstance(self.config, ProductionRefitConfig):
            raise TypeError("config must be ProductionRefitConfig.")
        self.writer = artifact_writer or ProductionModelArtifactWriter(paths)

    def refit(
        self,
        specification: ProductionTrainingSpec,
        observations: ProductionObservationSet,
        *,
        code_version: str,
    ) -> ProductionModelFitResult:
        parameters = _validate_common(
            self.config,
            specification,
            observations,
            ModelFamily.RANKING,
            code_version,
        )
        if not self.config.ranking.require_complete_daily_groups:
            raise ValueError("Production ranker requires complete daily groups.")
        raw_labels = observations.y.to_numpy(dtype=np.float64, na_value=np.nan)
        maximum = self.config.model.ranking.maximum_relevance_grade
        if (
            not np.isfinite(raw_labels).all()
            or not np.equal(raw_labels, np.floor(raw_labels)).all()
            or (raw_labels < 0).any()
            or (raw_labels > maximum).any()
        ):
            raise ModelTrainingError(
                f"Production relevance grades must be integers in [0, {maximum}]."
            )
        group_sizes = observations.dates.groupby(
            observations.dates, sort=False
        ).transform("size")
        minimum = self.config.ranking.minimum_group_size
        if (group_sizes < minimum).any():
            raise ModelTrainingError(
                f"Every production ranking date must contain at least {minimum} rows."
            )
        dates = observations.dates
        changes = dates.ne(dates.shift())
        qid = changes.cumsum().sub(1).astype("int64").rename("qid")
        if not dates.groupby(qid, sort=False).nunique().eq(1).all():
            raise ModelTrainingError("Production ranking qids split a daily group.")
        adapter = XGBoostNDCGRankerAdapter(specification.key, parameters)
        adapter.fit_production(
            observations.X,
            observations.y,
            qid=qid,
            sample_weight=observations.sample_weight,
        )
        score = adapter.predict_score(observations.X)
        if score.shape != (len(observations),) or not np.isfinite(score).all():
            raise ModelTrainingError("Production ranker scores are invalid.")
        groups = int(qid.nunique())
        group_fingerprint = fingerprint(
            {
                "qid": qid,
                "dates": dates,
                "sizes": group_sizes,
                "weights": observations.sample_weight.groupby(qid, sort=False).first(),
            }
        )
        report = _report(
            specification,
            observations,
            adapter,
            base_rows=len(observations),
            ranking_groups=groups,
            ranking_group_fingerprint=group_fingerprint,
        )
        return self.writer.write(
            adapter,
            specification,
            report,
            code_version=code_version.strip(),
        )


class ProductionEstimatorRefitter:
    """Family dispatcher for one already-validated production training spec."""

    def __init__(
        self,
        config: ProductionRefitConfig | None = None,
        paths: Paths = DEFAULT_PATHS,
        *,
        artifact_writer: ProductionModelArtifactWriter | None = None,
    ) -> None:
        self.config = config or ProductionRefitConfig()
        writer = artifact_writer or ProductionModelArtifactWriter(paths)
        self.quantile = ProductionQuantileRefitter(
            self.config, paths, artifact_writer=writer
        )
        self.classifier = ProductionClassifierRefitter(
            self.config, paths, artifact_writer=writer
        )
        self.ranker = ProductionRankerRefitter(
            self.config, paths, artifact_writer=writer
        )

    def refit(
        self,
        specification: ProductionTrainingSpec,
        observations: ProductionObservationSet,
        *,
        code_version: str,
        calibration_split=None,
    ) -> ProductionModelFitResult:
        if specification.key.family is ModelFamily.QUANTILE:
            if calibration_split is not None:
                raise ValueError(
                    "Only classifier refits may receive calibration_split."
                )
            return self.quantile.refit(
                specification, observations, code_version=code_version
            )
        if specification.key.family is ModelFamily.CLASSIFICATION:
            return self.classifier.refit(
                specification,
                observations,
                code_version=code_version,
                calibration_split=calibration_split,
            )
        if calibration_split is not None:
            raise ValueError("Only classifier refits may receive calibration_split.")
        return self.ranker.refit(specification, observations, code_version=code_version)


__all__ = [
    "ProductionClassifierRefitter",
    "ProductionEstimatorRefitter",
    "ProductionQuantileRefitter",
    "ProductionRankerRefitter",
]
