###############################################################################
# Feature Report Module
#
# File:
#     src/features/feature_report.py
#
# Description
# -----------
# Reporting infrastructure for the feature engineering pipeline.
#
# This module is responsible for collecting, organizing and exporting
# feature engineering diagnostics.
#
# Responsibilities
# ----------------
# - Report configuration
# - Report data container
# - Abstract report sections
# - Report builder
# - Report exporter interface
#
# This iteration intentionally contains NO analysis logic.
# Inventory, correlation, feature importance, selection statistics,
# markdown rendering and HTML rendering will be implemented in
# subsequent iterations.
###############################################################################

from __future__ import annotations

from abc import ABC
from abc import abstractmethod

from collections import OrderedDict

from dataclasses import dataclass
from dataclasses import field

from datetime import datetime

from pathlib import Path

from typing import Any

###############################################################################
# Feature Report Configuration
###############################################################################

@dataclass(slots=True)
class FeatureReportConfig:
    """
    Configuration of the reporting subsystem.
    """

    ###########################################################################
    # General
    ###########################################################################

    title: str = "Feature Engineering Report"

    include_timestamp: bool = True

    decimal_places: int = 4

    ###########################################################################
    # Export
    ###########################################################################

    export_markdown: bool = True

    export_html: bool = False

    output_directory: Path | None = None

    ###########################################################################
    # Display
    ###########################################################################

    max_features_to_display: int = 100

    sort_descending: bool = True

###############################################################################
# Base Report Section
###############################################################################

class ReportSection(ABC):
    """
    Base class for every report section.
    """

    @property
    @abstractmethod
    def title(self) -> str:
        ...

    ###########################################################################

    @abstractmethod
    def generate(self) -> dict:
        """
        Generate section content.

        Returns
        -------
        dict
            Structured section data.
        """
        ...

###############################################################################
# Feature Report
###############################################################################

@dataclass(slots=True)
class FeatureReport:
    """
    Complete feature engineering report.
    """

    title: str

    created_at: datetime

    sections: OrderedDict[str, dict] = field(
        default_factory=OrderedDict
    )

    ###########################################################################

    def add_section(
        self,
        name: str,
        content: dict,
    ) -> None:

        self.sections[name] = content

    ###########################################################################

    def get_section(
        self,
        name: str,
    ) -> dict:

        return self.sections[name]

###############################################################################
# Report Builder
###############################################################################

class ReportBuilder:
    """
    Assemble a complete report from multiple report sections.
    """

    def __init__(
        self,
        config: FeatureReportConfig,
    ):

        self.config = config

        self.sections: list[ReportSection] = []

    ###########################################################################

    def register(
        self,
        section: ReportSection,
    ) -> None:

        self.sections.append(section)

    ###########################################################################

    def build(
        self,
    ) -> FeatureReport:

        report = FeatureReport(

            title=self.config.title,

            created_at=datetime.now(),

        )

        for section in self.sections:

            report.add_section(

                section.title,

                section.generate(),

            )

        return report

###############################################################################
# Report Exporter
###############################################################################

class ReportExporter:
    """
    Base exporter.

    Markdown and HTML exporters will be implemented
    in later iterations.
    """

    ###########################################################################

    def export_markdown(
        self,
        report: FeatureReport,
        path: Path,
    ) -> None:

        raise NotImplementedError("Markdown exporter has not been implemented.")

    ###########################################################################

    def export_html(
        self,
        report: FeatureReport,
        path: Path,
    ) -> None:

        raise NotImplementedError("HTML exporter has not been implemented.")

###############################################################################
# Feature Inventory Section
###############################################################################

class FeatureInventorySection(ReportSection):
    """
    Report describing the generated feature inventory.

    This report answers:

    - How many features exist?
    - Which feature modules generated them?
    - How many features does each module contribute?
    - What percentage of the total feature space belongs to each module?
    """

    def __init__(
        self,
        feature_names: list[str],
        feature_module_map: dict[str, str],
    ):

        self.feature_names = feature_names

        self.feature_module_map = feature_module_map

    ###########################################################################

    @property
    def title(self) -> str:

        return "Feature Inventory"

    ###########################################################################

    def generate(self) -> dict[str, Any]:

        module_features: dict[str, list[str]] = {}

        #######################################################################
        # Group features by module
        #######################################################################

        for feature in self.feature_names:

            module = self.feature_module_map.get(
                feature,
                "Unknown",
            )

            module_features.setdefault(
                module,
                [],
            ).append(feature)

        #######################################################################
        # Build module summary
        #######################################################################

        total_features = len(self.feature_names)

        module_summary = []

        for module in sorted(module_features.keys()):

            features = sorted(module_features[module])

            count = len(features)

            module_summary.append({

                "module":
                    module,

                "feature_count":
                    count,

                "percentage":
                    (
                        100.0 * count / total_features
                        if total_features > 0
                        else 0.0
                    ),

                "features":
                    features,
            })

        #######################################################################
        # Generate report
        #######################################################################

        return {

            "total_features":
                total_features,

            "total_modules":
                len(module_summary),

            "modules":
                module_summary,
        }

###############################################################################
# Data Quality Report
###############################################################################

class DataQualitySection(ReportSection):
    """
    Report describing the quality of the generated feature matrix.
    """

    def __init__(
        self,
        X: pd.DataFrame,
    ):

        self.X = X

    ###########################################################################

    @property
    def title(self) -> str:

        return "Data Quality"

    ###########################################################################

    def generate(
        self,
    ) -> dict[str, Any]:

        #######################################################################
        # Missing values
        #######################################################################

        missing_ratio = self.X.isna().mean()

        #######################################################################
        # Infinite values
        #######################################################################

        numeric = self.X.select_dtypes(
            include=np.number,
        )

        infinite_count = pd.Series(
            0,
            index=self.X.columns,
            dtype=np.int64,
        )

        if not numeric.empty:

            infinite_count.loc[numeric.columns] = (
                np.isinf(numeric)
                .sum(axis=0)
                .astype(np.int64)
            )

        #######################################################################
        # Constant features
        #######################################################################

        nunique = self.X.nunique(
            dropna=False,
        )

        constant_mask = nunique <= 1

        #######################################################################
        # Variance
        #######################################################################

        variance = pd.Series(
            np.nan,
            index=self.X.columns,
            dtype=np.float64,
        )

        if not numeric.empty:

            variance.loc[numeric.columns] = (
                numeric.var(
                    axis=0,
                    ddof=0,
                )
            )

        zero_variance = variance.fillna(0.0) <= 0.0

        #######################################################################
        # Per-feature summary
        #######################################################################

        feature_summary = []

        for feature in self.X.columns:

            feature_summary.append({

                "feature":
                    feature,

                "dtype":
                    str(self.X[feature].dtype),

                "missing_ratio":
                    float(missing_ratio.loc[feature]),

                "missing_count":
                    int(
                        self.X[feature]
                        .isna()
                        .sum()
                    ),

                "infinite_count":
                    int(
                        infinite_count.loc[feature]
                    ),

                "unique_values":
                    int(
                        nunique.loc[feature]
                    ),

                "constant":
                    bool(
                        constant_mask.loc[feature]
                    ),

                "variance":
                    (
                        None
                        if pd.isna(
                            variance.loc[feature]
                        )
                        else float(
                            variance.loc[feature]
                        )
                    ),
            })

        #######################################################################
        # Global summary
        #######################################################################

        return {

            "total_features":
                self.X.shape[1],

            "total_samples":
                self.X.shape[0],

            "features_with_missing":
                int(
                    (missing_ratio > 0).sum()
                ),

            "features_with_infinite":
                int(
                    (infinite_count > 0).sum()
                ),

            "constant_features":
                int(
                    constant_mask.sum()
                ),

            "zero_variance_features":
                int(
                    zero_variance.sum()
                ),

            "feature_summary":
                feature_summary,
        }