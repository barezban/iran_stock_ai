"""Focused correctness and export tests for feature reporting."""

from __future__ import annotations

import csv
import json
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from src.features.feature_report import (
    DataQualitySection,
    FeatureInventorySection,
    FeatureReport,
    FeatureReportConfig,
    ReportBuilder,
    ReportExporter,
)


def _quality_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "constant_numeric": [1.0, 1.0, 1.0, 1.0],
            "variable_numeric": [1.0, 2.0, np.inf, 4.0],
            "all_missing_numeric": [np.nan, np.nan, np.nan, np.nan],
            "constant_text": ["same", "same", "same", "same"],
            "variable_text": ["a", "b", None, "d"],
        }
    )


def _report(config: FeatureReportConfig) -> FeatureReport:
    frame = _quality_frame()
    builder = ReportBuilder(config)
    builder.register(
        FeatureInventorySection(
            list(frame.columns),
            {
                "constant_numeric": "Price",
                "variable_numeric": "Price",
                "all_missing_numeric": "Quality",
                "constant_text": "Metadata",
            },
        )
    )
    builder.register(DataQualitySection(frame))
    return builder.build()


def test_data_quality_distinguishes_zero_variance_from_unsupported_variance() -> None:
    quality = DataQualitySection(_quality_frame()).generate()
    summaries = {
        item["feature"]: item for item in quality["feature_summary"]
    }

    assert quality["numeric_features"] == 3
    assert quality["non_numeric_features"] == 2
    assert quality["features_with_infinite"] == 1
    assert quality["zero_variance_features"] == 1
    assert quality["constant_features"] == 3
    assert summaries["constant_numeric"]["zero_variance"] is True
    assert summaries["constant_numeric"]["variance"] == pytest.approx(0.0)
    assert summaries["constant_text"]["constant"] is True
    assert summaries["constant_text"]["variance"] is None
    assert summaries["constant_text"]["zero_variance"] is None
    assert summaries["all_missing_numeric"]["constant"] is True
    assert summaries["all_missing_numeric"]["zero_variance"] is False


def test_data_quality_section_snapshots_input_by_default() -> None:
    frame = _quality_frame()
    section = DataQualitySection(frame)
    frame["constant_numeric"] = np.arange(len(frame), dtype=float)

    quality = section.generate()

    assert quality["zero_variance_features"] == 1


def test_inventory_groups_features_and_marks_unknown_ownership() -> None:
    section = FeatureInventorySection(
        ["a", "b", "c"],
        {"a": "Momentum", "b": "Momentum"},
    )

    inventory = section.generate()

    assert inventory["total_features"] == 3
    assert inventory["total_modules"] == 2
    modules = {item["module"]: item for item in inventory["modules"]}
    assert modules["Momentum"]["feature_count"] == 2
    assert modules["Momentum"]["percentage"] == pytest.approx(200.0 / 3.0)
    assert modules["Unknown"]["features"] == ["c"]


def test_report_builder_preserves_order_and_rejects_duplicate_sections() -> None:
    config = FeatureReportConfig(include_timestamp=False)
    inventory = FeatureInventorySection(["a"], {"a": "Price"})
    builder = ReportBuilder(config)
    builder.register(inventory)

    with pytest.raises(ValueError, match="Duplicate report section"):
        builder.register(inventory)

    report = builder.build()
    assert report.created_at is None
    assert list(report.sections) == ["Feature Inventory"]


def test_report_sections_are_defensively_copied() -> None:
    report = FeatureReport("Report", None)
    content = {"items": ["a"]}
    report.add_section("Example", content)
    content["items"].append("b")
    retrieved = report.get_section("Example")
    retrieved["items"].append("c")

    assert report.get_section("Example") == {"items": ["a"]}


def test_all_export_formats_are_complete_and_deterministic(tmp_path) -> None:
    config = FeatureReportConfig(
        title="Feature <Audit>",
        include_timestamp=False,
        decimal_places=2,
        export_markdown=True,
        export_html=True,
        export_json=True,
        export_csv=True,
        output_directory=tmp_path,
        max_features_to_display=2,
        sort_descending=False,
    )
    report = _report(config)
    exporter = ReportExporter(config)

    outputs = exporter.export_configured(report, "daily_features")

    assert set(outputs) == {"markdown", "html", "json", "csv"}
    assert all(path.is_file() for path in outputs.values())
    markdown = outputs["markdown"].read_text(encoding="utf-8")
    html_text = outputs["html"].read_text(encoding="utf-8")
    payload = json.loads(outputs["json"].read_text(encoding="utf-8"))
    with outputs["csv"].open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.reader(stream))

    assert markdown.startswith("# Feature <Audit>")
    assert "additional rows omitted" in markdown
    assert "<title>Feature &lt;Audit&gt;</title>" in html_text
    assert "<h1>Feature &lt;Audit&gt;</h1>" in html_text
    assert payload["created_at"] is None
    assert payload["sections"]["Feature Inventory"]["modules"][1][
        "percentage"
    ] == pytest.approx(40.0)
    assert csv_rows[0] == ["path", "value"]
    assert any(
        row[0] == "sections.Data Quality.zero_variance_features" and row[1] == "1"
        for row in csv_rows
    )
    assert not list(tmp_path.glob("*.tmp"))


def test_direct_export_creates_parent_directory(tmp_path) -> None:
    config = FeatureReportConfig(include_timestamp=False)
    target = tmp_path / "nested" / "report.json"

    written = ReportExporter(config).export_json(_report(config), target)

    assert written == target.resolve()
    assert json.loads(written.read_text(encoding="utf-8"))["title"] == config.title


def test_configured_export_requires_directory_and_safe_stem() -> None:
    config = FeatureReportConfig(include_timestamp=False)
    exporter = ReportExporter(config)
    report = _report(config)

    with pytest.raises(ValueError, match="output_directory"):
        exporter.export_configured(report)
    with pytest.raises(ValueError, match="safe filename"):
        ReportExporter(
            FeatureReportConfig(output_directory=".")  # type: ignore[arg-type]
        ).export_configured(report, "../escape")


def test_configuration_is_immutable_and_rejects_invalid_values(tmp_path) -> None:
    config = FeatureReportConfig(output_directory=tmp_path)
    assert config.output_directory == tmp_path.resolve()
    with pytest.raises(FrozenInstanceError):
        config.title = "changed"  # type: ignore[misc]
    with pytest.raises(ValueError, match="decimal_places"):
        FeatureReportConfig(decimal_places=-1)
    with pytest.raises(ValueError, match="max_features"):
        FeatureReportConfig(max_features_to_display=0)
    with pytest.raises(TypeError, match="boolean"):
        FeatureReportConfig(export_html=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: FeatureInventorySection(["a", "a"], {}),
        lambda: FeatureInventorySection([""], {}),
        lambda: DataQualitySection(pd.DataFrame([[1, 2]], columns=["a", "a"])),
    ],
)
def test_sections_reject_ambiguous_schema(factory) -> None:
    with pytest.raises((TypeError, ValueError)):
        factory()
