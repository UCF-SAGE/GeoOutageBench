"""Plot Task 1 and Task 3 macro results as grouped bar charts.

Reads the macro blocks written by ``evaluate_task1_nl2temporalsparql.py`` and
``evaluate_task3_spatiotemporal_kgqa.py`` and renders poster-ready comparisons of
GPT-5.5, Gemini 3.1 Pro, and Claude Opus 4.7.

Outputs (PNG at 300 dpi and vector PDF) are written to ``Benchmark/figures``:

  task1_nl2sparql_bars.{png,pdf}   Task 1 alignment / schema / spatiotemporal F1
  task3_kgqa_bars.{png,pdf}        Task 3 answer accuracy, ranking, and SRS
  task1_task3_bars.{png,pdf}       both panels stacked, for a single poster slot

Usage:
  python plot_task1_task3_results.py
  python plot_task1_task3_results.py --figure-width 6.5 --output-dir ../poster
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle


DEFAULT_EVAL_DIR = Path(__file__).with_name("eval_outputs")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("figures")

# Model display name -> (task1 summary subdirectory, task3 summary subdirectory).
# Order here fixes both the bar order and the categorical color assignment.
MODELS: list[tuple[str, str, str]] = [
    ("GPT-5.5", "gpt", "gpt"),
    ("Gemini 3.1 Pro", "gemini", "gemini"),
    ("Claude Opus 4.7", "claude-4-7", "claude-4-7"),
]

# Categorical slots 1-3 of the validated palette. Color follows the model, not
# its rank, so the same model keeps its hue across both panels.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]

# Chart chrome and ink.
SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Metric key -> axis label. Syntax validity (1.000 for all three models), endpoint
# compatibility (1.000/0.979/1.000), and exact match (~0) are omitted because they
# carry no visual contrast; they stay in Table 3.
TASK1_METRICS: list[tuple[str, str]] = [
    ("interpretation_alignment_score", "Align."),
    ("class_f1", "Class F1"),
    ("property_f1", "Prop. F1"),
    ("schema_linking_f1", "Schema F1"),
    ("spatial_constraint_f1", "Spatial F1"),
    ("temporal_constraint_f1", "Temporal F1"),
    ("spatiotemporal_constraint_f1", "ST F1"),
]

TASK3_METRICS: list[tuple[str, str]] = [
    ("answer_precision", "Prec."),
    ("answer_recall", "Rec."),
    ("answer_f1", "Answer F1"),
    ("hits_at_1", "Hits@1"),
    ("mrr", "MRR"),
    ("ndcg_at_10", "nDCG@10"),
    ("spatiotemporal_relevance_score", "SRS"),
]

# Mark geometry, in inches: rounded data-ends and the surface gap between bars.
CORNER_RADIUS_IN = 0.045
BAR_GAP_IN = 0.022
GROUP_FILL = 0.80  # fraction of each category slot spanned by its group of bars
BAR_WIDTH_FRACTION = 0.78  # bar width as a fraction of its slot, keeping marks thin


def load_macro(summary_path: Path) -> dict[str, Any]:
    """Return the ``macro`` block of an evaluation summary."""
    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    macro = summary.get("macro")
    if not isinstance(macro, dict):
        raise ValueError(f"{summary_path} has no 'macro' block")
    return macro


def collect_task_scores(
    eval_dir: Path, task: str, metrics: list[tuple[str, str]]
) -> tuple[list[str], list[list[float]], int]:
    """Return display names, per-model metric rows, and the question count."""
    subdir_index = 1 if task == "task1" else 2
    task_dir = {
        "task1": eval_dir / "task1_nl2temporalsparql",
        "task3": eval_dir / "task3_spatiotemporal_kgqa",
    }[task]
    filename = f"{task}_summary.json"

    names: list[str] = []
    rows: list[list[float]] = []
    question_counts: set[int] = set()

    for model in MODELS:
        display_name = model[0]
        summary_path = task_dir / model[subdir_index] / filename
        if not summary_path.exists():
            raise FileNotFoundError(f"missing summary for {display_name}: {summary_path}")
        macro = load_macro(summary_path)
        missing = [key for key, _ in metrics if key not in macro]
        if missing:
            raise KeyError(f"{summary_path} is missing metrics: {', '.join(missing)}")
        names.append(display_name)
        rows.append([float(macro[key]) for key, _ in metrics])
        with summary_path.open(encoding="utf-8") as handle:
            question_counts.add(int(json.load(handle).get("question_count", 0)))

    return names, rows, max(question_counts)


def draw_rounded_bar(
    ax: plt.Axes,
    left: float,
    width: float,
    height: float,
    color: str,
    radius_x: float,
    radius_y: float,
    aspect: float,
) -> None:
    """Draw one bar with a rounded top anchored square to the baseline.

    The patch is extended below y=0 by one corner radius so the lower rounding
    falls outside the axes and is clipped away, leaving the bar flush on the
    baseline.
    """
    if height <= 0:
        return
    radius_x = min(radius_x, width / 2.0)
    patch = FancyBboxPatch(
        (left, -radius_y),
        width,
        height + radius_y,
        boxstyle=f"round,pad=0,rounding_size={radius_x}",
        mutation_aspect=aspect,
        linewidth=0,
        facecolor=color,
        clip_on=True,
    )
    ax.add_patch(patch)


def draw_panel(
    ax: plt.Axes,
    names: list[str],
    rows: list[list[float]],
    metrics: list[tuple[str, str]],
    title: str,
    subtitle: str,
    axes_width_in: float,
    axes_height_in: float,
    label_size: float,
    value_size: float,
    group_fill: float = GROUP_FILL,
    bar_width_fraction: float = BAR_WIDTH_FRACTION,
    value_precision: int = 3,
    y_top: float = 1.0,
) -> None:
    """Render one grouped bar panel onto ``ax``.

    ``group_fill`` and ``bar_width_fraction`` are exposed so panels with few
    categories can hold the same physical bar width as the seven-metric panels.
    ``y_top`` is the view ceiling; raise it above 1.0 to keep value labels on
    near-perfect bars clear of the subtitle. Gridlines stay on 0.0-1.0 either way.
    """
    n_groups = len(metrics)
    n_series = len(names)

    x_span = float(n_groups)
    y_span = y_top
    ax.set_xlim(-0.5, n_groups - 0.5)
    ax.set_ylim(0.0, y_span)

    # Inches per data unit, used to keep the rounding and gaps in real units.
    sx = axes_width_in / x_span
    sy = axes_height_in / y_span
    aspect = sx / sy
    radius_x = CORNER_RADIUS_IN / sx
    radius_y = CORNER_RADIUS_IN / sy
    gap_x = BAR_GAP_IN / sx

    slot = group_fill / n_series
    bar_width = min(slot * bar_width_fraction, slot - gap_x)

    for series_index, values in enumerate(rows):
        color = SERIES_COLORS[series_index % len(SERIES_COLORS)]
        offset = (series_index - (n_series - 1) / 2.0) * slot
        for group_index, value in enumerate(values):
            left = group_index + offset - bar_width / 2.0
            draw_rounded_bar(ax, left, bar_width, value, color, radius_x, radius_y, aspect)
            ax.text(
                group_index + offset,
                value + 0.018 * y_span,
                f"{value:.{value_precision}f}".lstrip("0"),
                ha="center",
                va="bottom",
                fontsize=value_size,
                color=TEXT_SECONDARY,
            )

    ax.set_xticks(range(n_groups))
    ax.set_xticklabels([label for _, label in metrics], fontsize=label_size, color=TEXT_PRIMARY)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=label_size - 0.5)
    ax.tick_params(axis="y", colors=TEXT_MUTED, length=0, pad=3)
    ax.tick_params(axis="x", colors=TEXT_PRIMARY, length=0, pad=5)

    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRIDLINE, linewidth=0.7, linestyle="-")
    ax.xaxis.grid(False)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_facecolor(SURFACE)

    ax.set_title(
        title,
        fontsize=label_size + 2.5,
        color=TEXT_PRIMARY,
        fontweight="bold",
        loc="left",
        pad=20,
    )
    ax.text(
        0.0,
        1.03,
        subtitle,
        transform=ax.transAxes,
        fontsize=label_size - 0.5,
        color=TEXT_MUTED,
        ha="left",
        va="bottom",
    )


def add_legend(fig: plt.Figure, names: list[str], y: float, font_size: float) -> None:
    handles = [
        Rectangle((0, 0), 1, 1, facecolor=SERIES_COLORS[i % len(SERIES_COLORS)], linewidth=0)
        for i in range(len(names))
    ]
    legend = fig.legend(
        handles,
        names,
        loc="lower center",
        bbox_to_anchor=(0.52, y),
        ncol=len(names),
        frameon=False,
        fontsize=font_size,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.5,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(TEXT_PRIMARY)


def save(fig: plt.Figure, output_dir: Path, stem: str, dpi: int) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for suffix in (".png", ".pdf"):
        path = output_dir / f"{stem}{suffix}"
        fig.savefig(path, dpi=dpi, facecolor=SURFACE)
        written.append(path)
    plt.close(fig)
    return written


def build_single_panel(
    names: list[str],
    rows: list[list[float]],
    metrics: list[tuple[str, str]],
    title: str,
    subtitle: str,
    width: float,
    height: float,
    **panel_kwargs: float,
) -> plt.Figure:
    left, right, bottom, top = 0.058, 0.985, 0.205, 0.845
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    ax = fig.add_subplot(111)
    draw_panel(
        ax,
        names,
        rows,
        metrics,
        title,
        subtitle,
        axes_width_in=width * (right - left),
        axes_height_in=height * (top - bottom),
        label_size=panel_kwargs.pop("label_size", 9.5),
        value_size=panel_kwargs.pop("value_size", 6.3),
        **panel_kwargs,
    )
    add_legend(fig, names, y=0.015, font_size=9.5)
    return fig


def build_stacked_panels(
    panels: list[tuple[list[str], list[list[float]], list[tuple[str, str]], str, str]],
    width: float,
    height: float,
) -> plt.Figure:
    left, right, bottom, top = 0.058, 0.985, 0.115, 0.915
    hspace = 0.45
    n_panels = len(panels)
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, hspace=hspace)
    # subplots_adjust spaces rows by hspace * (row height), so solve for that height.
    axes_height_in = height * (top - bottom) / (n_panels + hspace * (n_panels - 1))

    legend_names: list[str] = []
    for index, (names, rows, metrics, title, subtitle) in enumerate(panels, start=1):
        ax = fig.add_subplot(n_panels, 1, index)
        draw_panel(
            ax,
            names,
            rows,
            metrics,
            title,
            subtitle,
            axes_width_in=width * (right - left),
            axes_height_in=axes_height_in,
            label_size=9.5,
            value_size=6.3,
        )
        if not legend_names:
            legend_names = names
    add_legend(fig, legend_names, y=0.008, font_size=9.5)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-width", type=float, default=7.2, help="inches")
    parser.add_argument("--figure-height", type=float, default=3.3, help="inches, per panel")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType so the PDF stays editable
    plt.rcParams["svg.fonttype"] = "none"

    t1_names, t1_rows, t1_n = collect_task_scores(args.eval_dir, "task1", TASK1_METRICS)
    t3_names, t3_rows, t3_n = collect_task_scores(args.eval_dir, "task3", TASK3_METRICS)

    t1_title = "Task 1: NL→SPARQL interpretation quality"
    t1_subtitle = f"Macro scores over {t1_n} GeoOutageBench questions; higher is better"
    t3_title = "Task 3: Multimodal spatiotemporal KGQA"
    t3_subtitle = f"Macro answer-level scores over {t3_n} GeoOutageBench questions; higher is better"

    written: list[Path] = []
    written += save(
        build_single_panel(
            t1_names, t1_rows, TASK1_METRICS, t1_title, t1_subtitle,
            args.figure_width, args.figure_height,
        ),
        args.output_dir,
        "task1_nl2sparql_bars",
        args.dpi,
    )
    written += save(
        build_single_panel(
            t3_names, t3_rows, TASK3_METRICS, t3_title, t3_subtitle,
            args.figure_width, args.figure_height,
        ),
        args.output_dir,
        "task3_kgqa_bars",
        args.dpi,
    )
    written += save(
        build_stacked_panels(
            [
                (t1_names, t1_rows, TASK1_METRICS, t1_title, t1_subtitle),
                (t3_names, t3_rows, TASK3_METRICS, t3_title, t3_subtitle),
            ],
            args.figure_width,
            args.figure_height * 2,
        ),
        args.output_dir,
        "task1_task3_bars",
        args.dpi,
    )

    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
