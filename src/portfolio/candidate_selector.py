"""Deterministic Stage-B top-k candidate selection per forecast horizon."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.cache import fingerprint
from src.core.exceptions import ArtifactContractError
from src.inference import DailyInferenceConfig

from .configuration import PortfolioConfig
from .contracts import CandidateSelectionResult, PortfolioCandidate
from .prediction_input import ValidatedPortfolioPredictionInput


_BASE_CANDIDATE_COLUMNS = (
    "Date",
    "Symbol",
    "Horizon",
    "DailyRank",
    "RankingScore",
    "ExpectedReturn",
    "DownsideRisk",
    "Uncertainty",
)


class PortfolioCandidateSelector:
    """Select the configured Stage-B top-k independently for every horizon."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self.config = config or PortfolioConfig()
        if not isinstance(self.config, PortfolioConfig):
            raise TypeError("config must be PortfolioConfig.")

    def select(
        self,
        predictions: ValidatedPortfolioPredictionInput,
    ) -> CandidateSelectionResult:
        """Verify persisted ranks and return deterministic per-horizon candidates."""
        if not isinstance(predictions, ValidatedPortfolioPredictionInput):
            raise TypeError(
                "predictions must be ValidatedPortfolioPredictionInput."
            )
        if predictions.lineage.configuration_fingerprint != (
            self.config.configuration_fingerprint
        ):
            raise ArtifactContractError(
                "Prediction input was validated with a different portfolio policy."
            )
        if (
            predictions.lineage.target_schema_version
            != self.config.target_schema_version
        ):
            raise ArtifactContractError(
                "Prediction target schema differs from portfolio policy."
            )
        if predictions.horizons != self.config.horizons:
            raise ArtifactContractError(
                "Prediction input does not cover every portfolio horizon."
            )
        frame = predictions.dataframe
        if fingerprint(frame) != predictions.lineage.prediction_data_fingerprint:
            raise ArtifactContractError(
                "Prediction input changed after checksum validation."
            )
        missing = set(self._candidate_columns()).difference(frame.columns)
        if missing:
            raise ArtifactContractError(
                f"Candidate input columns are missing: {sorted(missing)}."
            )
        if frame.duplicated(["Date", "Symbol", "Horizon"]).any():
            raise ArtifactContractError("Candidate prediction identities are duplicated.")
        self._validate_date(frame, predictions)
        self._validate_complete_horizons(frame)
        ranked = self._validate_and_rank(frame)
        source = self._approved_universe(ranked, predictions)
        self._validate_complete_horizons(source)

        top_k = self.config.candidate_selection.top_k
        selected = (
            source.groupby("Horizon", sort=True, group_keys=False)
            .head(top_k)
            .reset_index(drop=True)
        )
        expected_per_horizon = min(top_k, source["Symbol"].nunique())
        counts = selected.groupby("Horizon")["Symbol"].nunique().to_dict()
        if any(counts.get(horizon) != expected_per_horizon for horizon in self.config.horizons):
            raise ArtifactContractError(
                "Top-k selection is incomplete for one or more horizons."
            )
        candidates = tuple(self._candidate(row, frame) for _, row in selected.iterrows())
        return CandidateSelectionResult(
            lineage=predictions.lineage,
            horizons=self.config.horizons,
            candidates=candidates,
            top_k=top_k,
            source_symbol_count=source["Symbol"].nunique(),
        )

    @staticmethod
    def _validate_date(
        frame: pd.DataFrame,
        predictions: ValidatedPortfolioPredictionInput,
    ) -> None:
        try:
            dates = pd.to_datetime(frame["Date"], errors="raise")
        except (TypeError, ValueError) as error:
            raise ArtifactContractError("Candidate prediction dates are invalid.") from error
        if set(dates) != {predictions.trading_date}:
            raise ArtifactContractError(
                "Candidate predictions differ from the validated trading date."
            )

    @staticmethod
    def _approved_universe(
        frame: pd.DataFrame,
        predictions: ValidatedPortfolioPredictionInput,
    ) -> pd.DataFrame:
        approved = predictions.request.approved_symbols
        if approved is None:
            return frame
        observed = set(frame["Symbol"].astype(str))
        missing = set(approved).difference(observed)
        if missing:
            raise ArtifactContractError(
                f"Approved symbols are absent from predictions: {sorted(missing)}."
            )
        selected = frame.loc[frame["Symbol"].isin(approved)]
        if selected.empty:
            raise ArtifactContractError("Approved symbol universe is empty.")
        return selected

    def _validate_complete_horizons(self, frame: pd.DataFrame) -> None:
        observed_horizons = tuple(
            sorted(int(value) for value in frame["Horizon"].unique())
        )
        if observed_horizons != self.config.horizons:
            raise ArtifactContractError(
                "Candidate input has incomplete horizon coverage."
            )
        symbols = tuple(sorted(frame["Symbol"].astype(str).unique()))
        if not symbols:
            raise ArtifactContractError("Candidate input contains no symbols.")
        for horizon in self.config.horizons:
            group = frame.loc[frame["Horizon"] == horizon]
            group_symbols = tuple(sorted(group["Symbol"].astype(str)))
            if group_symbols != symbols or len(group) != len(symbols):
                raise ArtifactContractError(
                    f"Candidate horizon {horizon} has incomplete symbol coverage."
                )

    def _validate_and_rank(self, frame: pd.DataFrame) -> pd.DataFrame:
        policy = self.config.candidate_selection
        if policy.tie_break_columns != ("RankingScore", "Symbol"):
            raise ArtifactContractError("Candidate tie-break policy is unsupported.")
        scores = pd.to_numeric(frame[policy.score_column], errors="coerce")
        ranks = pd.to_numeric(frame[policy.rank_column], errors="coerce")
        if (
            not np.isfinite(scores.to_numpy(dtype=np.float64)).all()
            or not np.isfinite(ranks.to_numpy(dtype=np.float64)).all()
            or (ranks <= 0).any()
            or not np.equal(ranks, np.floor(ranks)).all()
        ):
            raise ArtifactContractError(
                "Stage-B scores and ranks must be finite positive values."
            )
        ranked = frame.copy(deep=False).assign(
            RankingScore=scores.astype("float64"),
            DailyRank=ranks.astype("int64"),
        )
        ranked = ranked.sort_values(
            ["Horizon", "RankingScore", "Symbol"],
            ascending=[True, False, True],
            kind="stable",
            ignore_index=True,
        )
        expected_ranks = (
            ranked.groupby("Horizon", sort=False).cumcount() + 1
        ).astype("int64")
        if not ranked[policy.rank_column].reset_index(drop=True).equals(
            expected_ranks.reset_index(drop=True)
        ):
            raise ArtifactContractError(
                "Persisted DailyRank differs from score-descending, symbol-ascending order."
            )
        return ranked

    def _candidate(self, row: pd.Series, source: pd.DataFrame) -> PortfolioCandidate:
        self._validate_corrected_quantiles(row)
        identity = (
            (source["Date"] == row["Date"])
            & (source["Symbol"] == row["Symbol"])
            & (source["Horizon"] == row["Horizon"])
        )
        source_row = source.loc[identity]
        if len(source_row) != 1:
            raise ArtifactContractError(
                "Selected candidate does not map to exactly one prediction row."
            )
        return_prefix = self.config.return_event_target.removeprefix("Target_")
        safety_prefix = self.config.downside_safety_target.removeprefix("Target_")
        return PortfolioCandidate(
            symbol=str(row["Symbol"]),
            horizon=int(row["Horizon"]),
            daily_rank=int(row["DailyRank"]),
            ranking_score=float(row["RankingScore"]),
            expected_return=float(row["ExpectedReturn"]),
            return_probability=float(
                row[f"{return_prefix}CalibratedProbability"]
            ),
            drawdown_safety_probability=float(
                row[f"{safety_prefix}CalibratedProbability"]
            ),
            downside_risk=float(row["DownsideRisk"]),
            uncertainty=float(row["Uncertainty"]),
            median_time_to_peak=(
                None
                if "TimeToPeakQ50" not in row
                else float(row["TimeToPeakQ50"])
            ),
            source_row_fingerprint=fingerprint(
                source_row.reset_index(drop=True)
            ),
            downside_safety_target=self.config.downside_safety_target,
        )

    def _validate_corrected_quantiles(self, row: pd.Series) -> None:
        inference = DailyInferenceConfig.from_target_config(self.config.target_config)
        for _, prefix in inference.quantile_target_routes:
            q10 = float(row[f"{prefix}Q10"])
            q50 = float(row[f"{prefix}Q50"])
            q90 = float(row[f"{prefix}Q90"])
            if not q10 <= q50 <= q90:
                raise ArtifactContractError(
                    f"Corrected {prefix} quantiles are not monotonic."
                )
        q10 = float(row["MaximumReturnQ10"])
        q50 = float(row["MaximumReturnQ50"])
        q90 = float(row["MaximumReturnQ90"])
        expected = {
            "ExpectedReturn": q50,
            "DownsideRisk": q50 - q10,
            "Uncertainty": q90 - q10,
        }
        for name, value in expected.items():
            if not np.isclose(
                float(row[name]),
                value,
                rtol=1e-10,
                atol=1e-12,
            ):
                raise ArtifactContractError(
                    f"{name} was not derived from corrected maximum-return quantiles."
                )

    def _candidate_columns(self) -> tuple[str, ...]:
        inference = DailyInferenceConfig.from_target_config(self.config.target_config)
        return (
            *_BASE_CANDIDATE_COLUMNS,
            *(
                f"{prefix}CalibratedProbability"
                for _, prefix in inference.classification_target_routes
            ),
            *(
                f"{prefix}Q{level}"
                for _, prefix in inference.quantile_target_routes
                for level in (10, 50, 90)
            ),
        )


StageBCandidateSelector = PortfolioCandidateSelector


__all__ = ["PortfolioCandidateSelector", "StageBCandidateSelector"]
