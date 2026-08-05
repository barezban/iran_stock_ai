"""Structured diagnostics and deterministic feature-report exports."""

from __future__ import annotations

import csv
import html
import io
import json
import os
import tempfile
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class FeatureReportConfig:
    """Validated report presentation and export settings."""

    title: str = "Feature Engineering Report"
    include_timestamp: bool = True
    decimal_places: int = 4
    export_markdown: bool = True
    export_html: bool = False
    export_json: bool = False
    export_csv: bool = False
    output_directory: Path | None = None
    max_features_to_display: int = 100
    sort_descending: bool = True

    def __post_init__(self) -> None:
        title = self.title.strip() if isinstance(self.title, str) else ""
        if not title:
            raise ValueError("title cannot be blank.")
        object.__setattr__(self, "title", title)
        for name in (
            "include_timestamp",
            "export_markdown",
            "export_html",
            "export_json",
            "export_csv",
            "sort_descending",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be boolean.")
        if (
            not isinstance(self.decimal_places, int)
            or isinstance(self.decimal_places, bool)
            or not 0 <= self.decimal_places <= 12
        ):
            raise ValueError("decimal_places must be an integer in [0, 12].")
        if (
            not isinstance(self.max_features_to_display, int)
            or isinstance(self.max_features_to_display, bool)
            or self.max_features_to_display <= 0
        ):
            raise ValueError("max_features_to_display must be a positive integer.")
        if self.output_directory is not None:
            path = Path(self.output_directory).expanduser().resolve()
            object.__setattr__(self, "output_directory", path)


class ReportSection(ABC):
    """Interface for independently generated report sections."""

    @property
    @abstractmethod
    def title(self) -> str:
        """Return the unique section title."""
        raise NotImplementedError

    @abstractmethod
    def generate(self) -> dict[str, Any]:
        """Return JSON-compatible structured section content."""
        raise NotImplementedError


@dataclass(slots=True)
class FeatureReport:
    """Complete ordered feature-engineering report."""

    title: str
    created_at: datetime | None
    sections: OrderedDict[str, dict[str, Any]] = field(default_factory=OrderedDict)

    def __post_init__(self) -> None:
        title = self.title.strip() if isinstance(self.title, str) else ""
        if not title:
            raise ValueError("Report title cannot be blank.")
        self.title = title
        if self.created_at is not None and not isinstance(self.created_at, datetime):
            raise TypeError("created_at must be datetime or None.")

    def add_section(self, name: str, content: Mapping[str, Any]) -> None:
        """Append a uniquely named section using a defensive content copy."""
        normalized = name.strip() if isinstance(name, str) else ""
        if not normalized:
            raise ValueError("Section name cannot be blank.")
        if normalized in self.sections:
            raise ValueError(f"Duplicate report section: {normalized!r}.")
        if not isinstance(content, Mapping):
            raise TypeError("Section content must be a mapping.")
        self.sections[normalized] = deepcopy(dict(content))

    def get_section(self, name: str) -> dict[str, Any]:
        """Return a defensive copy of one section."""
        return deepcopy(self.sections[name])

    def to_dict(self) -> dict[str, Any]:
        """Return the complete report as a detached structured mapping."""
        return {
            "title": self.title,
            "created_at": self.created_at,
            "sections": deepcopy(self.sections),
        }


class ReportBuilder:
    """Assemble a report from validated, uniquely titled sections."""

    def __init__(self, config: FeatureReportConfig) -> None:
        if not isinstance(config, FeatureReportConfig):
            raise TypeError("config must be FeatureReportConfig.")
        self.config = config
        self.sections: list[ReportSection] = []

    def register(self, section: ReportSection) -> None:
        """Register one section and reject duplicate titles immediately."""
        if not isinstance(section, ReportSection):
            raise TypeError("section must implement ReportSection.")
        title = section.title.strip()
        if not title:
            raise ValueError("Section title cannot be blank.")
        if any(existing.title == title for existing in self.sections):
            raise ValueError(f"Duplicate report section: {title!r}.")
        self.sections.append(section)

    def build(self) -> FeatureReport:
        """Generate all registered sections in deterministic registration order."""
        report = FeatureReport(
            title=self.config.title,
            created_at=datetime.now(UTC) if self.config.include_timestamp else None,
        )
        for section in self.sections:
            report.add_section(section.title, section.generate())
        return report


class ReportExporter:
    """Export structured reports without optional rendering dependencies."""

    def __init__(self, config: FeatureReportConfig | None = None) -> None:
        if config is not None and not isinstance(config, FeatureReportConfig):
            raise TypeError("config must be FeatureReportConfig when provided.")
        self.config = config or FeatureReportConfig()

    def export_markdown(self, report: FeatureReport, path: Path) -> Path:
        """Write a readable Markdown report atomically."""
        normalized = self._normalized_report(report)
        lines = [f"# {normalized['title']}", ""]
        if normalized["created_at"] is not None:
            lines.extend((f"Generated: {normalized['created_at']}", ""))
        sections = normalized["sections"]
        for section_name, content in sections.items():
            lines.extend((f"## {section_name}", ""))
            lines.extend(self._markdown_mapping(content))
            lines.append("")
        return self._write_text(path, "\n".join(lines).rstrip() + "\n")

    def export_html(self, report: FeatureReport, path: Path) -> Path:
        """Write a standalone, escaped HTML report atomically."""
        normalized = self._normalized_report(report)
        title = html.escape(str(normalized["title"]))
        body = [f"<h1>{title}</h1>"]
        if normalized["created_at"] is not None:
            body.append(
                f"<p class=\"timestamp\">Generated: "
                f"{html.escape(str(normalized['created_at']))}</p>"
            )
        for section_name, content in normalized["sections"].items():
            body.append(f"<section><h2>{html.escape(str(section_name))}</h2>")
            body.append(self._html_mapping(content))
            body.append("</section>")
        document = "\n".join(
            (
                "<!doctype html>",
                '<html lang="en"><head><meta charset="utf-8">',
                f"<title>{title}</title>",
                "<style>body{font-family:system-ui,sans-serif;max-width:1200px;"
                "margin:2rem auto;padding:0 1rem;color:#1f2937}table{border-collapse:"
                "collapse;width:100%;margin:.75rem 0}th,td{border:1px solid #d1d5db;"
                "padding:.4rem;text-align:left}th{background:#f3f4f6}.timestamp{color:"
                "#6b7280}code{white-space:pre-wrap}</style></head><body>",
                *body,
                "</body></html>",
            )
        )
        return self._write_text(path, document + "\n")

    def export_json(self, report: FeatureReport, path: Path) -> Path:
        """Write the complete normalized report as UTF-8 JSON."""
        payload = json.dumps(
            self._normalized_report(report),
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
        )
        return self._write_text(path, payload + "\n")

    def export_csv(self, report: FeatureReport, path: Path) -> Path:
        """Write a lossless long-form ``path,value`` CSV representation."""
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("path", "value"))
        for key, value in self._flatten(self._normalized_report(report)):
            writer.writerow((key, value))
        return self._write_text(path, stream.getvalue())

    def export_configured(
        self,
        report: FeatureReport,
        base_name: str = "feature_report",
    ) -> dict[str, Path]:
        """Write every format enabled by configuration."""
        name = base_name.strip() if isinstance(base_name, str) else ""
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("base_name must be a safe filename stem.")
        directory = self.config.output_directory
        if directory is None:
            raise ValueError("output_directory is required for configured export.")
        exporters = (
            ("markdown", self.config.export_markdown, ".md", self.export_markdown),
            ("html", self.config.export_html, ".html", self.export_html),
            ("json", self.config.export_json, ".json", self.export_json),
            ("csv", self.config.export_csv, ".csv", self.export_csv),
        )
        outputs: dict[str, Path] = {}
        for format_name, enabled, suffix, exporter in exporters:
            if enabled:
                outputs[format_name] = exporter(report, directory / f"{name}{suffix}")
        return outputs

    def _normalized_report(self, report: FeatureReport) -> dict[str, Any]:
        if not isinstance(report, FeatureReport):
            raise TypeError("report must be FeatureReport.")
        return self._normalize(report.to_dict())

    def _normalize(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return OrderedDict(
                (str(key), self._normalize(item)) for key, item in value.items()
            )
        if isinstance(value, (list, tuple)):
            return [self._normalize(item) for item in value]
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.generic):
            return self._normalize(value.item())
        if isinstance(value, float):
            if not np.isfinite(value):
                return None
            return round(value, self.config.decimal_places)
        if value is None or isinstance(value, (str, int, bool)):
            return value
        return str(value)

    def _display_sequence(self, values: Sequence[Any]) -> list[Any]:
        visible = list(values)
        if visible and all(not isinstance(item, Mapping) for item in visible):
            try:
                visible = sorted(visible, key=str, reverse=self.config.sort_descending)
            except TypeError:
                pass
        return visible[: self.config.max_features_to_display]

    def _markdown_mapping(self, content: Mapping[str, Any]) -> list[str]:
        lines: list[str] = []
        for key, value in content.items():
            label = str(key).replace("_", " ").title()
            if isinstance(value, Mapping):
                lines.extend((f"### {label}", ""))
                lines.extend(self._markdown_mapping(value))
            elif isinstance(value, list) and value and all(
                isinstance(item, Mapping) for item in value
            ):
                visible = self._display_sequence(value)
                headers = list(
                    dict.fromkeys(
                        str(column) for item in visible for column in item.keys()
                    )
                )
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for item in visible:
                    cells = [self._inline(item.get(header)) for header in headers]
                    lines.append("| " + " | ".join(cells) + " |")
                if len(value) > len(visible):
                    lines.append(f"\n_{len(value) - len(visible)} additional rows omitted._")
            elif isinstance(value, list):
                visible = self._display_sequence(value)
                lines.append(f"- **{label}:** {self._inline(visible)}")
                if len(value) > len(visible):
                    lines.append(f"  _{len(value) - len(visible)} additional items omitted._")
            else:
                lines.append(f"- **{label}:** {self._inline(value)}")
        return lines

    def _html_mapping(self, content: Mapping[str, Any]) -> str:
        parts: list[str] = []
        for key, value in content.items():
            label = html.escape(str(key).replace("_", " ").title())
            if isinstance(value, Mapping):
                parts.append(f"<h3>{label}</h3>{self._html_mapping(value)}")
            elif isinstance(value, list) and value and all(
                isinstance(item, Mapping) for item in value
            ):
                visible = self._display_sequence(value)
                headers = list(
                    dict.fromkeys(
                        str(column) for item in visible for column in item.keys()
                    )
                )
                rows = [
                    "<tr>" + "".join(f"<th>{html.escape(header)}</th>" for header in headers) + "</tr>"
                ]
                for item in visible:
                    rows.append(
                        "<tr>"
                        + "".join(
                            f"<td>{html.escape(self._inline(item.get(header)))}</td>"
                            for header in headers
                        )
                        + "</tr>"
                    )
                parts.append(f"<h3>{label}</h3><table>{''.join(rows)}</table>")
                if len(value) > len(visible):
                    parts.append(f"<p>{len(value) - len(visible)} additional rows omitted.</p>")
            else:
                displayed = self._display_sequence(value) if isinstance(value, list) else value
                parts.append(
                    f"<p><strong>{label}:</strong> "
                    f"{html.escape(self._inline(displayed))}</p>"
                )
        return "".join(parts)

    def _inline(self, value: Any) -> str:
        omitted = 0
        if isinstance(value, list):
            visible = self._display_sequence(value)
            omitted = len(value) - len(visible)
            text = json.dumps(visible, ensure_ascii=False, separators=(",", ":"))
        elif isinstance(value, dict):
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            text = "" if value is None else str(value)
        if omitted:
            text += f" (+{omitted} omitted)"
        return text.replace("|", "\\|").replace("\n", " ")

    @classmethod
    def _flatten(cls, value: Any, prefix: str = "") -> list[tuple[str, str]]:
        rows: list[tuple[str, str]] = []
        if isinstance(value, Mapping):
            for key, item in value.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                rows.extend(cls._flatten(item, path))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                rows.extend(cls._flatten(item, f"{prefix}[{index}]"))
        else:
            rows.append((prefix, "" if value is None else str(value)))
        return rows

    @staticmethod
    def _write_text(path: Path, content: str) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, target)
        finally:
            Path(temporary_name).unlink(missing_ok=True)
        return target


class FeatureInventorySection(ReportSection):
    """Summarize feature ownership by generator/module."""

    def __init__(
        self,
        feature_names: Sequence[str],
        feature_module_map: Mapping[str, str],
    ) -> None:
        names = tuple(feature_names)
        if any(not isinstance(name, str) or not name.strip() for name in names):
            raise ValueError("feature_names must contain non-blank strings.")
        if len(set(names)) != len(names):
            raise ValueError("feature_names must be unique.")
        modules = dict(feature_module_map)
        if any(
            not isinstance(feature, str)
            or not isinstance(module, str)
            or not module.strip()
            for feature, module in modules.items()
        ):
            raise ValueError("feature_module_map must contain valid string mappings.")
        self.feature_names = names
        self.feature_module_map = {
            feature: module.strip() for feature, module in modules.items()
        }

    @property
    def title(self) -> str:
        return "Feature Inventory"

    def generate(self) -> dict[str, Any]:
        module_features: dict[str, list[str]] = {}
        for feature in self.feature_names:
            module = self.feature_module_map.get(feature, "Unknown")
            module_features.setdefault(module, []).append(feature)
        total = len(self.feature_names)
        modules = []
        for module in sorted(module_features):
            features = sorted(module_features[module])
            count = len(features)
            modules.append(
                {
                    "module": module,
                    "feature_count": count,
                    "percentage": 100.0 * count / total if total else 0.0,
                    "features": features,
                }
            )
        return {
            "total_features": total,
            "total_modules": len(modules),
            "modules": modules,
        }


class DataQualitySection(ReportSection):
    """Profile missingness, infinities, cardinality, and numeric variance."""

    def __init__(self, X: pd.DataFrame, *, copy: bool = True) -> None:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if not X.columns.is_unique:
            raise ValueError("Data-quality columns must be unique.")
        if any(not isinstance(column, str) or not column.strip() for column in X.columns):
            raise ValueError("Data-quality columns must be non-blank strings.")
        if not isinstance(copy, bool):
            raise TypeError("copy must be boolean.")
        self.X = X.copy(deep=True) if copy else X

    @property
    def title(self) -> str:
        return "Data Quality"

    def generate(self) -> dict[str, Any]:
        missing_ratio = self.X.isna().mean()
        numeric = self.X.select_dtypes(include=np.number)
        numeric_columns = set(numeric.columns)
        infinite_count = pd.Series(0, index=self.X.columns, dtype=np.int64)
        if numeric.shape[1]:
            infinite_count.loc[numeric.columns] = np.isinf(
                numeric.to_numpy(dtype=np.float64)
            ).sum(axis=0)

        observed_unique = self.X.nunique(dropna=True)
        constant_mask = observed_unique.le(1)
        variance = (
            numeric.replace([np.inf, -np.inf], np.nan)
            .var(axis=0, ddof=0)
            .reindex(self.X.columns)
            .astype(np.float64)
        )
        zero_variance = pd.Series(False, index=self.X.columns, dtype=bool)
        defined_numeric = variance.notna() & pd.Series(
            self.X.columns.isin(numeric.columns), index=self.X.columns
        )
        zero_variance.loc[defined_numeric] = np.isclose(
            variance.loc[defined_numeric], 0.0
        )

        feature_summary: list[dict[str, Any]] = []
        for feature in self.X.columns:
            is_numeric = feature in numeric_columns
            variance_value = variance.loc[feature]
            feature_summary.append(
                {
                    "feature": feature,
                    "dtype": str(self.X[feature].dtype),
                    "numeric": is_numeric,
                    "missing_ratio": float(missing_ratio.loc[feature]),
                    "missing_count": int(self.X[feature].isna().sum()),
                    "infinite_count": int(infinite_count.loc[feature]),
                    "unique_values": int(observed_unique.loc[feature]),
                    "constant": bool(constant_mask.loc[feature]),
                    "variance": (
                        float(variance_value) if pd.notna(variance_value) else None
                    ),
                    "zero_variance": (
                        bool(zero_variance.loc[feature]) if is_numeric else None
                    ),
                }
            )

        return {
            "total_features": self.X.shape[1],
            "total_samples": self.X.shape[0],
            "numeric_features": len(numeric_columns),
            "non_numeric_features": self.X.shape[1] - len(numeric_columns),
            "features_with_missing": int(missing_ratio.gt(0.0).sum()),
            "features_with_infinite": int(infinite_count.gt(0).sum()),
            "constant_features": int(constant_mask.sum()),
            "zero_variance_features": int(zero_variance.sum()),
            "feature_summary": feature_summary,
        }
