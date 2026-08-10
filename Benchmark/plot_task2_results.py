"""Plot Task 2 (Ontology Utility) macro results as bar charts.

Task 2 reports two metrics per source: Query Coverage (Relevance) and Query
Closeness (Accuracy). Coverage is 1.00 for the gold workload and for every model,
so the model comparison lives entirely in Closeness. This script renders the gold
reference alongside GPT-5.5, Gemini 3.1 Pro, and Claude Opus 4.7.

It reads the ``macro`` blocks written by ``evaluate_task2_ontocheck.py``:
  eval_outputs/task2_ontocheck/{gold,gpt-5.5,gemini-3-1,claude-4-7}/task2_summary.json

Outputs (PNG at 300 dpi and vector PDF) go to ``Benchmark/figures``:
  task2_closeness_bars.{png,pdf}         Query Closeness, gold vs. three models
  task2_ontology_utility_bars.{png,pdf}  Coverage (top) and Closeness (bottom)

Usage:
  python plot_task2_results.py
  python plot_task2_results.py --figure-width 6.5 --output-dir ../poster
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Shared palette, chrome, and the rounded-bar helper, so all three task figures
# read as one system.
from plot_task1_task3_results import (
    BASELINE,
    CORNER_RADIUS_IN,
    GRIDLINE,
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    draw_rounded_bar,
    load_macro,
    save,
)


DEFAULT_EVAL_DIR = Path(__file__).with_name("eval_outputs")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("figures")

# Reference gray for the gold standard (deliberately near-neutral so it reads as
# "reference", not a competing model) followed by the three model identity colors
# used in the Task 1 and Task 3 figures.
GOLD_COLOR = "#8f8d86"
MODEL_BLUE = "#2a78d6"
MODEL_ORANGE = "#eb6834"
MODEL_GREEN = "#1baf7a"

# (display name, task2 summary subdirectory, bar color). Order fixes the bar order.
SOURCES: list[tuple[str, str, str]] = [
    ("Gold", "gold", GOLD_COLOR),
    ("GPT-5.5", "gpt-5.5", MODEL_BLUE),
    ("Gemini 3.1 Pro", "gemini-3-1", MODEL_ORANGE),
    ("Claude Opus 4.7", "claude-4-7", MODEL_GREEN),
]

# Bar geometry, in inches.
CORNER_RADIUS_TASK2_IN = CORNER_RADIUS_IN
BAR_WIDTH_FRACTION = 0.62  # bar width as a fraction of its category slot


def collect_task2(eval_dir: Path) -> tuple[list[str], list[str], list[float], list[float], list[int]]:
    """Return names, colors, coverage, closeness, and interpretation counts."""
    task_dir = eval_dir / "task2_ontocheck"
    names: list[str] = []
    colors: list[str] = []
    coverage: list[float] = []
    closeness: list[float] = []
    counts: list[int] = []

    for display_name, subdir, color in SOURCES:
        summary_path = task_dir / subdir / "task2_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"missing Task 2 summary for {display_name}: {summary_path}")
        macro = load_macro(summary_path)
        for key in ("relevance", "accuracy"):
            if key not in macro:
                raise KeyError(f"{summary_path} is missing metric '{key}'")
        names.append(display_name)
        colors.append(color)
        coverage.append(float(macro["relevance"]))
        closeness.append(float(macro["accuracy"]))
        with summary_path.open(encoding="utf-8") as handle:
            counts.append(int(json.load(handle).get("result_count", 0)))

    return names, colors, coverage, closeness, counts


def draw_bars(
    ax: plt.Axes,
    names: list[str],
    colors: list[str],
    values: list[float],
    y_top: float,
    y_ticks: list[float],
    value_fmt: str,
    title: str,
    subtitle: str,
    axes_width_in: float,
    axes_height_in: float,
    label_size: float,
    value_size: float,
) -> None:
    """Render one single-series bar panel (one bar per source).

    ``y_top`` is the view ceiling (ylim); ``y_ticks`` are the labeled gridlines,
    whose max may sit below ``y_top`` to leave headroom for value labels.
    """
    n = len(names)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(0.0, y_top)

    sx = axes_width_in / float(n)
    sy = axes_height_in / y_top
    aspect = sx / sy
    radius_x = CORNER_RADIUS_TASK2_IN / sx
    radius_y = CORNER_RADIUS_TASK2_IN / sy
    bar_width = BAR_WIDTH_FRACTION

    label_pad = y_top * 0.014
    for index, (color, value) in enumerate(zip(colors, values)):
        draw_rounded_bar(ax, index - bar_width / 2.0, bar_width, value, color, radius_x, radius_y, aspect)
        ax.text(
            index,
            value + label_pad,
            value_fmt.format(value),
            ha="center",
            va="bottom",
            fontsize=value_size,
            color=TEXT_SECONDARY,
        )

    ax.set_xticks(range(n))
    ax.set_xticklabels(names, fontsize=label_size, color=TEXT_PRIMARY)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels([f"{t:g}" for t in y_ticks], fontsize=label_size - 0.5)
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


def build_closeness_panel(
    names: list[str],
    colors: list[str],
    closeness: list[float],
    subtitle: str,
    width: float,
    height: float,
) -> plt.Figure:
    left, right, bottom, top = 0.088, 0.985, 0.115, 0.815
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top)
    ax = fig.add_subplot(111)
    draw_bars(
        ax,
        names,
        colors,
        closeness,
        y_top=0.10,
        y_ticks=[0.0, 0.02, 0.04, 0.06, 0.08, 0.10],
        value_fmt="{:.4f}",
        title="Task 2: Ontology utility — query closeness",
        subtitle=subtitle,
        axes_width_in=width * (right - left),
        axes_height_in=height * (top - bottom),
        label_size=9.5,
        value_size=8.0,
    )
    return fig


def build_two_panel(
    names: list[str],
    colors: list[str],
    coverage: list[float],
    closeness: list[float],
    coverage_subtitle: str,
    closeness_subtitle: str,
    footnote: str,
    width: float,
    height: float,
) -> plt.Figure:
    left, right, bottom, top = 0.088, 0.985, 0.115, 0.90
    hspace = 0.55
    n_panels = 2
    fig = plt.figure(figsize=(width, height), facecolor=SURFACE)
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, hspace=hspace)
    axes_height_in = height * (top - bottom) / (n_panels + hspace * (n_panels - 1))
    axes_width_in = width * (right - left)

    ax_top = fig.add_subplot(2, 1, 1)
    draw_bars(
        ax_top,
        names,
        colors,
        coverage,
        y_top=1.15,
        y_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        value_fmt="{:.2f}",
        title="Task 2a: Query coverage (relevance)",
        subtitle=coverage_subtitle,
        axes_width_in=axes_width_in,
        axes_height_in=axes_height_in,
        label_size=9.5,
        value_size=8.0,
    )
    ax_bottom = fig.add_subplot(2, 1, 2)
    draw_bars(
        ax_bottom,
        names,
        colors,
        closeness,
        y_top=0.10,
        y_ticks=[0.0, 0.02, 0.04, 0.06, 0.08, 0.10],
        value_fmt="{:.4f}",
        title="Task 2b: Query closeness (accuracy)",
        subtitle=closeness_subtitle,
        axes_width_in=axes_width_in,
        axes_height_in=axes_height_in,
        label_size=9.5,
        value_size=8.0,
    )
    fig.text(0.088, 0.028, footnote, fontsize=8.0, color=TEXT_MUTED, ha="left", va="bottom")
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
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["svg.fonttype"] = "none"

    names, colors, coverage, closeness, counts = collect_task2(args.eval_dir)

    count_note = " · ".join(f"{name} {n}" for name, n in zip(names, counts))
    closeness_subtitle = (
        "Mean schema-utilization density per interpretation; query coverage = 1.00 for all sources"
    )
    coverage_subtitle = "Fraction of workload vocabulary declared by GeoOutageOnto"
    footnote = f"SPARQL interpretations scored per source: {count_note}"

    written: list[Path] = []
    written += save(
        build_closeness_panel(
            names, colors, closeness, closeness_subtitle, args.figure_width, args.figure_height
        ),
        args.output_dir,
        "task2_closeness_bars",
        args.dpi,
    )
    written += save(
        build_two_panel(
            names, colors, coverage, closeness, coverage_subtitle, closeness_subtitle, footnote,
            args.figure_width, args.figure_height * 2,
        ),
        args.output_dir,
        "task2_ontology_utility_bars",
        args.dpi,
    )

    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
