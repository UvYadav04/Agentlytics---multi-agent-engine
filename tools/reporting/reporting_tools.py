import json
import logging
import math
import os
import re
import shutil
import uuid
from datetime import date, datetime
from typing import Optional

import pandas as pd

from sandbox.path_resolver import InvalidArtifactIdError, get_parquet_path
from tools.reporting.models import ChartSpec
from tools.reporting.report_writer import compose_report_markdown

logger = logging.getLogger("tools.reporting")

PALETTE = [
    "#CC785C",
    "#4A7C7C",
    "#D9A566",
    "#8B6F9E",
    "#B0562B",
    "#6B8F71",
    "#C4956C",
    "#5F7A99",
    "#A8754A",
    "#D97757",
]

_HEX_SUFFIX_RE = re.compile(r"_[0-9a-f]{8}$")


class ReportingTools:
    def __init__(self, storage, output_dir: str = "data/reports"):
        self.storage = storage
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_csv(self, workspace_id: str, file_id: str, name: Optional[str] = None) -> str:
        folder = self._new_folder(name, "export")
        dataframe = self._read_dataframe(workspace_id, file_id)
        path = os.path.join(folder, "data.csv")
        dataframe.to_csv(path, index=False)
        self._copy_source(workspace_id, file_id, folder)
        return path

    def _deterministic_report_template(
        self,
        title: str,
        objective: str,
        summary: str,
        findings: list,
        open_questions: Optional[list] = None,
        name: Optional[str] = None,
    ) -> str:
        """Rigid title/summary/findings template - internal fallback used only by generate_report
        when the LLM composition fails, not exposed as its own tool."""
        lines = [f"# {title}", "", f"**Objective:** {objective}", "", "## Summary", "", summary]

        if findings:
            lines += ["", "## Findings"]
            for i, finding in enumerate(findings, 1):
                lines.append(f"{i}. {finding}")

        if open_questions:
            lines += ["", "## Open Questions"]
            for question in open_questions:
                lines.append(f"- {question}")

        folder = self._new_folder(name or title, "report")
        path = os.path.join(folder, "report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        return path

    async def generate_report(
        self,
        title: str,
        objective: str,
        context: str,
        open_questions: Optional[list] = None,
        name: Optional[str] = None,
    ) -> str:
        """LLM-composed markdown report from an already-written context string. Falls back to a
        deterministic title/summary/findings template (treating `context` as the summary) if the
        composition call fails or returns nothing usable, so this never surfaces a broken/empty
        report."""
        markdown, ok = await compose_report_markdown(title, objective, context)
        if not ok:
            logger.warning(
                "generate_report: LLM composition failed for %r, falling back to the "
                "deterministic template", title,
            )
            return self._deterministic_report_template(
                title, objective, context, findings=[], open_questions=open_questions, name=name,
            )

        folder = self._new_folder(name or title, "report")
        path = os.path.join(folder, "report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(markdown)
        return path

    def render_single_chart(self, workspace_id: str, spec: ChartSpec, name: Optional[str] = None) -> str:
        folder = self._new_folder(name or spec.title, "chart")
        dataframe = self._read_dataframe(workspace_id, spec.file_id)
        self._copy_source(workspace_id, spec.file_id, folder)
        section = self._render_section(dataframe, spec)
        html = self._render_html(section["title"], [section], source_count=1)
        path = os.path.join(folder, "chart.html")
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        return path

    def generate_realtime_dashboard_bundle(
        self,
        workspace_id: str,
        title: str,
        sections: list,
        transform_script: str,
        file_ids: list,
        name: Optional[str] = None,
    ) -> str:
        folder = self._new_folder(name or title, "dashboard")
        charts_meta = []

        for index, raw_spec in enumerate(sections):
            spec = self._to_chart_spec(raw_spec)
            dataframe = self._read_dataframe(workspace_id, spec.file_id)
            self._copy_source(workspace_id, spec.file_id, folder)
            section = self._render_section(dataframe, spec)

            html_filename = f"chart_{index}.html"
            html = self._render_html(section["title"], [section], source_count=1)
            with open(os.path.join(folder, html_filename), "w", encoding="utf-8") as f:
                f.write(html)

            charts_meta.append({
                "name": spec.name or self._slugify(spec.title) or f"chart_{index}",
                "html_filename": html_filename,
                "chart_type": spec.chart_type,
                "title": section["title"],
                "label_column": spec.label_column,
                "value_columns": spec.value_columns,
                "time_column": spec.time_column,
                "series_column": spec.series_column,
                "value_column": spec.value_column,
                "x_column": spec.x_column,
                "y_column": spec.y_column,
                "z_column": spec.z_column,
                "bins": spec.bins,
            })

        manifest = {
            "title": title,
            "file_ids": file_ids,
            "transform_script": transform_script,
            "charts": charts_meta,
        }
        manifest_path = os.path.join(folder, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        return manifest_path

    @classmethod
    def _render_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if spec.chart_type in ("bar", "line"):
            return cls._categorical_section(dataframe, spec)
        if spec.chart_type == "timeline":
            return cls._timeline_section(dataframe, spec)
        if spec.chart_type in ("scatter3d", "surface"):
            return cls._chart3d_section(dataframe, spec)
        if spec.chart_type == "pie":
            return cls._pie_section(dataframe, spec)
        if spec.chart_type == "histogram":
            return cls._histogram_section(dataframe, spec)
        if spec.chart_type == "box":
            return cls._box_section(dataframe, spec)
        if spec.chart_type == "heatmap":
            return cls._heatmap_section(dataframe, spec)
        raise ValueError(
            f"unknown chart_type '{spec.chart_type}' - use one of: "
            "bar, line, timeline, scatter3d, surface, pie, histogram, box, heatmap"
        )

    @staticmethod
    def _slugify(text: Optional[str]) -> str:
        if not text:
            return ""
        return re.sub(r"[^0-9a-zA-Z]+", "_", text).strip("_").lower()

    @staticmethod
    def _to_chart_spec(raw) -> ChartSpec:
        if isinstance(raw, ChartSpec):
            return raw
        if isinstance(raw, str):
            return ChartSpec(file_id=raw)
        return ChartSpec(**raw)

    def _new_folder(self, name: Optional[str], default_stem: str) -> str:
        safe_name = re.sub(r"[^0-9a-zA-Z_-]", "_", name)[:60] if name else ""
        safe_name = safe_name.strip("_") or f"{default_stem}_{uuid.uuid4().hex[:8]}"
        folder = os.path.join(self.output_dir, date.today().isoformat(), safe_name)
        os.makedirs(folder, exist_ok=True)
        return folder

    def _artifact_path(self, workspace_id: str, file_id: str) -> str:
        return get_parquet_path(self.storage.root_dir, workspace_id, file_id)

    def _read_dataframe(self, workspace_id: str, file_id: str) -> pd.DataFrame:
        return self.storage.read(self._artifact_path(workspace_id, file_id))

    def _copy_source(self, workspace_id: str, file_id: str, folder: str) -> None:
        try:
            path = self._artifact_path(workspace_id, file_id)
            if os.path.isfile(path):
                shutil.copy2(path, folder)
        except (OSError, InvalidArtifactIdError):
            pass

    @staticmethod
    def _safe(value):
        if isinstance(value, float) and math.isnan(value):
            return None
        return value

    @staticmethod
    def _humanize(file_id: str, fallback: str) -> str:
        base = _HEX_SUFFIX_RE.sub("", str(file_id))
        base = re.sub(r"[_-]+", " ", base).strip()
        return base.title() if base else fallback

    @classmethod
    def _pivot_datasets(cls, df: pd.DataFrame, index_col: str, series_col: str, value_col: str) -> tuple:
        pivot = df.pivot_table(index=index_col, columns=series_col, values=value_col, aggfunc="sum")
        labels = [str(v) for v in pivot.index.tolist()]
        datasets = [
            {"label": str(col), "data": [cls._safe(v) for v in pivot[col].tolist()]}
            for col in pivot.columns
        ]
        return labels, datasets

    @classmethod
    def _categorical_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        y_label = None
        if spec.series_column and spec.value_column:
            if not spec.label_column:
                raise ValueError(
                    f"chart_type '{spec.chart_type}' with series_column requires label_column "
                    "too (the categorical axis to group by)"
                )
            labels, datasets = cls._pivot_datasets(
                dataframe, spec.label_column, spec.series_column, spec.value_column
            )
            x_label = spec.label_column
            y_label = spec.value_column
        else:
            numeric_cols = [c for c in dataframe.columns if pd.api.types.is_numeric_dtype(dataframe[c])]
            label_col = spec.label_column or next(
                (c for c in dataframe.columns if c not in numeric_cols), dataframe.columns[0]
            )
            value_cols = (
                spec.value_columns
                or ([spec.value_column] if spec.value_column else [])
                or numeric_cols[:5]
            )
            rows = dataframe.head(50)
            labels = rows[label_col].astype(str).tolist()
            datasets = [
                {"label": col, "data": [cls._safe(v) for v in rows[col].tolist()]}
                for col in value_cols
            ]
            x_label = label_col
            y_label = value_cols[0] if len(value_cols) == 1 else None

        return {
            "kind": "chartjs",
            "chart_type": spec.chart_type,
            "title": spec.title or cls._humanize(spec.file_id, "Chart"),
            "source": str(spec.file_id),
            "row_count": len(dataframe),
            "x_label": x_label,
            "y_label": y_label,
            "labels": labels,
            "datasets": datasets,
        }

    @classmethod
    def _timeline_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not spec.time_column:
            raise ValueError("chart_type 'timeline' requires time_column")
        df = dataframe.sort_values(spec.time_column)
        y_label = None

        if spec.series_column and spec.value_column:
            labels, datasets = cls._pivot_datasets(df, spec.time_column, spec.series_column, spec.value_column)
            y_label = spec.value_column
        else:
            value_cols = (
                spec.value_columns
                or ([spec.value_column] if spec.value_column else [])
                or [
                    c for c in df.columns
                    if c != spec.time_column and pd.api.types.is_numeric_dtype(df[c])
                ][:5]
            )
            if not value_cols:
                raise ValueError(
                    "chart_type 'timeline' requires either value_columns, or "
                    "series_column + value_column"
                )
            labels = df[spec.time_column].astype(str).tolist()
            datasets = [
                {"label": col, "data": [cls._safe(v) for v in df[col].tolist()]}
                for col in value_cols
            ]
            y_label = value_cols[0] if len(value_cols) == 1 else None

        return {
            "kind": "chartjs",
            "chart_type": "line",
            "title": spec.title or cls._humanize(spec.file_id, "Timeline"),
            "source": str(spec.file_id),
            "row_count": len(df),
            "x_label": spec.time_column,
            "y_label": y_label,
            "labels": labels,
            "datasets": datasets,
        }

    @classmethod
    def _chart3d_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not (spec.x_column and spec.y_column and spec.z_column):
            raise ValueError(f"chart_type '{spec.chart_type}' requires x_column, y_column, and z_column")
        df = dataframe.head(2000)
        title = spec.title or cls._humanize(spec.file_id, "3D Chart")
        source = str(spec.file_id)

        if spec.chart_type == "surface":
            pivot = df.pivot_table(
                index=spec.y_column, columns=spec.x_column, values=spec.z_column, aggfunc="mean"
            )
            z_matrix = [[cls._safe(v) for v in row] for row in pivot.values.tolist()]
            return {
                "kind": "plotly",
                "plot_type": "surface",
                "title": title,
                "source": source,
                "row_count": len(df),
                "x_label": spec.x_column,
                "y_label": spec.y_column,
                "z_label": spec.z_column,
                "x": [str(c) for c in pivot.columns.tolist()],
                "y": [str(i) for i in pivot.index.tolist()],
                "z": z_matrix,
            }

        return {
            "kind": "plotly",
            "plot_type": "scatter3d",
            "title": title,
            "source": source,
            "row_count": len(df),
            "x_label": spec.x_column,
            "y_label": spec.y_column,
            "z_label": spec.z_column,
            "x": [cls._safe(v) for v in df[spec.x_column].tolist()],
            "y": [cls._safe(v) for v in df[spec.y_column].tolist()],
            "z": [cls._safe(v) for v in df[spec.z_column].tolist()],
        }

    @classmethod
    def _pie_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not (spec.label_column and spec.value_column):
            raise ValueError("chart_type 'pie' requires label_column and value_column")
        rows = dataframe.head(20)
        return {
            "kind": "chartjs",
            "chart_type": "pie",
            "title": spec.title or cls._humanize(spec.file_id, "Pie Chart"),
            "source": str(spec.file_id),
            "row_count": len(dataframe),
            "x_label": spec.label_column,
            "y_label": spec.value_column,
            "labels": rows[spec.label_column].astype(str).tolist(),
            "datasets": [{
                "label": spec.value_column,
                "data": [cls._safe(v) for v in rows[spec.value_column].tolist()],
            }],
        }

    @classmethod
    def _histogram_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not spec.value_column:
            raise ValueError("chart_type 'histogram' requires value_column")
        df = dataframe.head(5000)
        title = spec.title or cls._humanize(spec.file_id, "Histogram")
        section = {
            "kind": "plotly",
            "plot_type": "histogram",
            "title": title,
            "source": str(spec.file_id),
            "row_count": len(df),
            "x_label": spec.value_column,
            "y_label": "Count",
            "bins": spec.bins,
        }
        if spec.series_column:
            section["groups"] = [
                {"name": str(key), "x": [cls._safe(v) for v in group[spec.value_column].tolist()]}
                for key, group in df.groupby(spec.series_column)
            ]
        else:
            section["x"] = [cls._safe(v) for v in df[spec.value_column].tolist()]
        return section

    @classmethod
    def _box_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not spec.value_column:
            raise ValueError(
                "chart_type 'box' requires value_column (optionally label_column to group into "
                "multiple boxes)"
            )
        df = dataframe.head(5000)
        title = spec.title or cls._humanize(spec.file_id, "Box Plot")
        section = {
            "kind": "plotly",
            "plot_type": "box",
            "title": title,
            "source": str(spec.file_id),
            "row_count": len(df),
            "x_label": spec.label_column,
            "y_label": spec.value_column,
        }
        if spec.label_column:
            section["groups"] = [
                {"name": str(key), "y": [cls._safe(v) for v in group[spec.value_column].tolist()]}
                for key, group in df.groupby(spec.label_column)
            ]
        else:
            section["y"] = [cls._safe(v) for v in df[spec.value_column].tolist()]
        return section

    @classmethod
    def _heatmap_section(cls, dataframe: pd.DataFrame, spec: ChartSpec) -> dict:
        if not (spec.x_column and spec.y_column and spec.z_column):
            raise ValueError("chart_type 'heatmap' requires x_column, y_column, and z_column")
        df = dataframe.head(20000)
        pivot = df.pivot_table(
            index=spec.y_column, columns=spec.x_column, values=spec.z_column, aggfunc="mean"
        )
        return {
            "kind": "plotly",
            "plot_type": "heatmap",
            "title": spec.title or cls._humanize(spec.file_id, "Heatmap"),
            "source": str(spec.file_id),
            "row_count": len(df),
            "x_label": spec.x_column,
            "y_label": spec.y_column,
            "z_label": spec.z_column,
            "x": [str(c) for c in pivot.columns.tolist()],
            "y": [str(i) for i in pivot.index.tolist()],
            "z": [[cls._safe(v) for v in row] for row in pivot.values.tolist()],
        }

    @staticmethod
    def _chip(chart_type: str) -> str:
        return {
            "bar": "Bar", "line": "Line", "timeline": "Timeline",
            "scatter3d": "3D Scatter", "surface": "3D Surface",
            "pie": "Pie", "histogram": "Histogram", "box": "Box Plot", "heatmap": "Heatmap",
        }.get(chart_type, chart_type.title())

    @classmethod
    def _render_html(cls, title: str, sections: list, source_count: int) -> str:
        chartjs_sections = [s for s in sections if s["kind"] == "chartjs"]
        plotly_sections = [s for s in sections if s["kind"] == "plotly"]

        cards = []
        chart_scripts = []
        plot_scripts = []
        chartjs_i = 0
        plotly_i = 0

        for section in sections:
            chip = cls._chip(section.get("chart_type") or section.get("plot_type"))
            card_id = f"card{len(cards)}"
            if section["kind"] == "chartjs":
                canvas_id = f"chart{chartjs_i}"
                cards.append(cls._card_html(section, chip, f'<canvas id="{canvas_id}"></canvas>'))
                chart_scripts.append(cls._chartjs_script(canvas_id, section, chartjs_i))
                chartjs_i += 1
            else:
                plot_id = f"plot{plotly_i}"
                cards.append(cls._card_html(section, chip, f'<div id="{plot_id}" class="plot-el"></div>'))
                plot_scripts.append(cls._plotly_script(plot_id, section))
                plotly_i += 1

        plotly_cdn = (
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.32.0/plotly.min.js"></script>'
            if plotly_sections else ""
        )
        generated = datetime.now().strftime("%B %d, %Y at %I:%M %p")
        file_word = "file" if source_count == 1 else "files"

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.0/chart.umd.min.js"></script>
{plotly_cdn}
<style>{cls._css()}</style>
</head>
<body>
<div class="page">
  <header class="page-header">
    <div>
      <h1>{title}</h1>
      <p class="subtitle">Generated {generated} &middot; {source_count} data {file_word}</p>
    </div>
  </header>
  <main class="dashboard-grid">
    {"".join(cards)}
  </main>
  <footer class="page-footer">Built automatically from your data &mdash; hover any chart to explore.</footer>
</div>
<script>
const PALETTE = {json.dumps(PALETTE)};
function withAlpha(hex, alpha) {{
  const r = parseInt(hex.slice(1,3),16), g = parseInt(hex.slice(3,5),16), b = parseInt(hex.slice(5,7),16);
  return `rgba(${{r}},${{g}},${{b}},${{alpha}})`;
}}
Chart.defaults.font.family = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif";
Chart.defaults.font.size = 12.5;
Chart.defaults.color = "#83807A";
Chart.defaults.plugins.legend.labels.usePointStyle = true;
Chart.defaults.plugins.legend.labels.boxWidth = 8;
Chart.defaults.plugins.legend.labels.boxHeight = 8;
Chart.defaults.plugins.tooltip.backgroundColor = "#262624";
Chart.defaults.plugins.tooltip.padding = 10;
Chart.defaults.plugins.tooltip.cornerRadius = 8;
Chart.defaults.plugins.tooltip.titleFont = {{ weight: '600' }};
{"".join(chart_scripts)}
{"".join(plot_scripts)}
</script>
<script>
// Reports/dashboards render inside a sandboxed iframe on the client with no
// fixed height (see AutoHeightIframe.tsx) - it sizes itself to whatever
// height we report here instead of clipping content or growing indefinitely.
// Posted on load, on any layout shift (fonts/images settling, Chart.js's
// animation, Plotly's own resize), and a couple of delayed catch-up calls
// for chart libraries that finish rendering a tick after 'load' fires.
(function() {{
  function postHeight() {{
    window.parent.postMessage(
      {{ source: "data-analyzer-chart", height: document.documentElement.scrollHeight }}, "*"
    );
  }}
  window.addEventListener("load", postHeight);
  if (window.ResizeObserver) {{
    new ResizeObserver(postHeight).observe(document.body);
  }} else {{
    window.addEventListener("resize", postHeight);
  }}
  setTimeout(postHeight, 300);
  setTimeout(postHeight, 1000);
}})();
</script>
</body>
</html>
"""

    @staticmethod
    def _card_html(section: dict, chip: str, body_html: str) -> str:
        row_count = section.get("row_count")
        stat = f'<span class="card-stat">{row_count:,} rows</span>' if row_count is not None else ""
        source = section.get("source", "")
        return f"""
    <section class="chart-card">
      <div class="card-header">
        <div>
          <h2>{section["title"]}</h2>
          <p class="card-source">{source}</p>
        </div>
        <div class="card-meta">
          <span class="chip">{chip}</span>
          {stat}
        </div>
      </div>
      <div class="chart-body">{body_html}</div>
    </section>"""

    @staticmethod
    def _chartjs_script(canvas_id: str, section: dict, index: int) -> str:
        chart_type = section["chart_type"]
        datasets = section["datasets"]
        multi = len(datasets) > 1
        datasets_json = json.dumps(datasets)

        is_pie = chart_type in ("pie", "doughnut")
        dataset_styling = f"""
        opts.data.datasets.forEach(function(ds, i) {{
          const color = PALETTE[i % PALETTE.length];
          if ("{chart_type}" === "bar") {{
            ds.backgroundColor = withAlpha(color, 0.82);
            ds.hoverBackgroundColor = color;
            ds.borderRadius = 6;
            ds.borderSkipped = false;
            ds.maxBarThickness = 46;
          }} else if ({json.dumps(is_pie)}) {{
            ds.backgroundColor = ds.data.map(function(_, j) {{ return PALETTE[j % PALETTE.length]; }});
            ds.borderColor = "#FFFFFF";
            ds.borderWidth = 2;
            ds.hoverOffset = 8;
          }} else {{
            ds.borderColor = color;
            ds.backgroundColor = withAlpha(color, 0.12);
            ds.pointBackgroundColor = color;
            ds.pointRadius = {"2.5" if multi else "3"};
            ds.pointHoverRadius = 5;
            ds.borderWidth = 2.5;
            ds.tension = 0.35;
            ds.fill = {"false" if multi else "true"};
          }}
        }});
        """

        x_label = section.get("x_label")
        y_label = section.get("y_label")
        x_title = f'{{ display: true, text: {json.dumps(x_label)}, color: "#A39E92", font: {{ weight: "600" }} }}' if x_label else '{ display: false }'
        y_title = f'{{ display: true, text: {json.dumps(y_label)}, color: "#A39E92", font: {{ weight: "600" }} }}' if y_label else '{ display: false }'
        show_legend = multi or is_pie
        scales_config = "{}" if is_pie else f"""{{
        x: {{ title: {x_title}, grid: {{ display: false }}, ticks: {{ maxRotation: 40, minRotation: 0 }} }},
        y: {{ title: {y_title}, grid: {{ color: "#EDEAE0" }}, beginAtZero: true }}
      }}"""

        return f"""
(function() {{
  const opts = {{
    type: {json.dumps(chart_type)},
    data: {{ labels: {json.dumps(section["labels"])}, datasets: {datasets_json} }},
    options: {{
      responsive: true,
      maintainAspectRatio: false,
      interaction: {{ mode: 'index', intersect: false }},
      plugins: {{
        legend: {{ display: {json.dumps(show_legend)}, position: 'bottom' }},
      }},
      scales: {scales_config}
    }}
  }};
  {dataset_styling}
  new Chart(document.getElementById({json.dumps(canvas_id)}), opts);
}})();
"""

    @staticmethod
    def _plotly_script(plot_id: str, section: dict) -> str:
        plot_type = section["plot_type"]
        base_layout = {
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(0,0,0,0)",
            "font": {"family": "-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial,sans-serif", "color": "#3D3929"},
            "margin": {"l": 10, "r": 10, "b": 10, "t": 10},
        }
        cartesian_layout = {
            **base_layout,
            "margin": {"l": 56, "r": 24, "b": 52, "t": 24},
        }
        warm_colorscale = [
            [0.0, "#F5F4EE"], [0.25, "#E8C4A8"], [0.5, "#D9A566"],
            [0.75, "#CC785C"], [1.0, "#8B4A32"],
        ]

        if plot_type in ("surface", "scatter3d"):
            layout = {**base_layout, "scene": {
                "xaxis": {"title": section.get("x_label") or "X", "gridcolor": "#EDEAE0"},
                "yaxis": {"title": section.get("y_label") or "Y", "gridcolor": "#EDEAE0"},
                "zaxis": {"title": section.get("z_label") or "Z", "gridcolor": "#EDEAE0"},
            }}
            if plot_type == "surface":
                traces = [{
                    "type": "surface", "x": section["x"], "y": section["y"], "z": section["z"],
                    "colorscale": warm_colorscale, "showscale": False,
                }]
            else:
                traces = [{
                    "type": "scatter3d", "mode": "markers",
                    "x": section["x"], "y": section["y"], "z": section["z"],
                    "marker": {
                        "size": 4, "color": section["z"], "colorscale": warm_colorscale,
                        "opacity": 0.85, "showscale": False,
                    },
                }]

        elif plot_type == "heatmap":
            layout = {**cartesian_layout,
                "xaxis": {"title": section.get("x_label") or "X", "gridcolor": "#EDEAE0", "automargin": True},
                "yaxis": {"title": section.get("y_label") or "Y", "gridcolor": "#EDEAE0", "automargin": True},
            }
            traces = [{
                "type": "heatmap", "x": section["x"], "y": section["y"], "z": section["z"],
                "colorscale": warm_colorscale,
            }]

        elif plot_type == "histogram":
            groups = section.get("groups")
            layout = {**cartesian_layout,
                "xaxis": {"title": section.get("x_label") or "X", "gridcolor": "#EDEAE0", "automargin": True},
                "yaxis": {"title": section.get("y_label") or "Count", "gridcolor": "#EDEAE0", "automargin": True},
                "barmode": "overlay",
                "showlegend": bool(groups),
                "legend": {"orientation": "h", "y": -0.25},
            }
            if groups:
                traces = []
                for i, group in enumerate(groups):
                    trace = {
                        "type": "histogram", "x": group["x"], "name": group["name"], "opacity": 0.65,
                        "marker": {"color": PALETTE[i % len(PALETTE)]},
                    }
                    if section.get("bins"):
                        trace["nbinsx"] = section["bins"]
                    traces.append(trace)
            else:
                trace = {"type": "histogram", "x": section["x"], "marker": {"color": PALETTE[0]}}
                if section.get("bins"):
                    trace["nbinsx"] = section["bins"]
                traces = [trace]

        elif plot_type == "box":
            groups = section.get("groups")
            layout = {**cartesian_layout,
                "xaxis": {"title": section.get("x_label"), "gridcolor": "#EDEAE0", "automargin": True},
                "yaxis": {"title": section.get("y_label") or "Y", "gridcolor": "#EDEAE0", "automargin": True},
                "showlegend": False,
            }
            if groups:
                traces = [
                    {"type": "box", "y": group["y"], "name": group["name"], "marker": {"color": PALETTE[i % len(PALETTE)]}}
                    for i, group in enumerate(groups)
                ]
            else:
                traces = [{
                    "type": "box", "y": section["y"], "marker": {"color": PALETTE[0]},
                    "name": section.get("y_label") or "",
                }]

        else:
            raise ValueError(f"unsupported plotly plot_type '{plot_type}'")

        config = {"displaylogo": False, "responsive": True}
        return (
            f"Plotly.newPlot({json.dumps(plot_id)}, {json.dumps(traces)}, "
            f"{json.dumps(layout)}, {json.dumps(config)});"
        )

    @staticmethod
    def _css() -> str:
        return """
:root {
  --bg: #F5F4EE;
  --card-bg: #FFFFFF;
  --border: #E8E4D9;
  --text: #262624;
  --text-muted: #83807A;
  --accent: #CC785C;
  --accent-dark: #B35F45;
  --accent-soft: #F3E4DC;
  --shadow: 0 1px 2px rgba(61,57,41,0.05), 0 4px 16px rgba(61,57,41,0.07);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.page { max-width: 1360px; margin: 0 auto; padding: 40px 32px 64px; }
.page-header { display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 32px; }
.page-header h1 { font-size: 28px; font-weight: 700; margin: 0 0 6px; letter-spacing: -0.02em; }
.subtitle { margin: 0; color: var(--text-muted); font-size: 14px; }
.dashboard-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(440px, 1fr));
  gap: 24px;
}
.chart-card {
  background: var(--card-bg);
  border: 1px solid var(--border);
  border-radius: 16px;
  box-shadow: var(--shadow);
  padding: 22px 24px 18px;
  display: flex;
  flex-direction: column;
  transition: box-shadow 0.2s ease, transform 0.2s ease;
}
.chart-card:hover { box-shadow: 0 2px 4px rgba(61,57,41,0.06), 0 12px 28px rgba(61,57,41,0.10); transform: translateY(-1px); }
.card-header { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 14px; }
.card-header h2 { font-size: 15.5px; font-weight: 650; margin: 0 0 2px; letter-spacing: -0.01em; }
.card-source { margin: 0; font-size: 12px; color: var(--text-muted); }
.card-meta { display: flex; align-items: center; gap: 8px; flex-shrink: 0; }
.chip {
  background: var(--accent-soft); color: var(--accent-dark); font-size: 11px; font-weight: 650;
  padding: 4px 9px; border-radius: 999px; letter-spacing: 0.02em; white-space: nowrap;
}
.card-stat { font-size: 12px; color: var(--text-muted); white-space: nowrap; }
.chart-body { position: relative; height: 340px; }
.plot-el { width: 100%; height: 100%; }
.page-footer { margin-top: 40px; text-align: center; font-size: 12.5px; color: var(--text-muted); }
@media (max-width: 520px) {
  .page { padding: 24px 16px 48px; }
  .dashboard-grid { grid-template-columns: 1fr; }
}
"""
