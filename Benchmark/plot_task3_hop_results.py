"""Plot Task 3 answer F1 broken out by query complexity (hop count).

The Task 3 evaluator already buckets every question by ``query_complexity``, so
this script reads the ``by_query_complexity`` blocks written by
``evaluate_task3_spatiotemporal_kgqa.py`` and renders one grouped bar panel
comparing GPT-5.5, Gemini 3.1 Pro, and Claude Opus 4.7 on 1-hop, 2-hop, and
multi-hop queries.

Inputs:
  eval_outputs/task3_spatiotemporal_kgqa/{gpt,gemini,claude-4-7}/task3_summary.json

Outputs (PNG at 300 dpi and vector PDF) go to ``Benchmark/figures``:
  task3_hop_f1_bars.{png,pdf}

Model colors, chrome, and bar geometry are imported from
``plot_task1_task3_results`` so this figure reads as part of the same system.

Usage:
  python plot_task3_hop_results.py
  python plot_task3_hop_results.py --figure-width 6.5 --output-dir ../poster
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from plot_task1_task3_results import MODELS, build_single_panel, save


DEFAULT_EVAL_DIR = Path(__file__).with_name("eval_outputs")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("figures")

# The metric being compared. Answer F1 is the headline answer-set score for Task 3.
METRIC_KEY = "answer_f1"

# (query_complexity value as written by the evaluator, axis label). Order fixes
# the group order, from shortest to longest reasoning chain.
HOP_BUCKETS: list[tuple[str, str]] = [
    ("1-hop", "1-hop"),
    ("2-hop", "2-hop"),
    ("multi-hop", "Multi-hop"),
]

# Three groups instead of seven, so the group of bars fills less of each slot to
# hold roughly the same physical bar width as the Task 1 / Task 3 metric panels.
HOP_GROUP_FILL = 0.45

# GPT-5.5 scores 0.992 on 2-hop; the extra headroom keeps that value label off
# the subtitle. Gridlines still stop at 1.0.
HOP_Y_TOP = 1.10


def collect_hop_scores(eval_dir: Path) -> tuple[list[str], list[list[float]], dict[str, int]]:
    """Return display names, per-model F1 rows, and the per-bucket question counts."""
    task_dir = eval_dir / "task3_spatiotemporal_kgqa"

    names: list[str] = []
    rows: list[list[float]] = []
    counts: dict[str, int] = {}

    for display_name, _task1_subdir, task3_subdir in MODELS:
        summary_path = task_dir / task3_subdir / "task3_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"missing Task 3 summary for {display_name}: {summary_path}")
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)

        buckets = summary.get("by_query_complexity")
        if not isinstance(buckets, dict):
            raise ValueError(f"{summary_path} has no 'by_query_complexity' block")
        missing = [key for key, _ in HOP_BUCKETS if key not in buckets]
        if missing:
            raise KeyError(f"{summary_path} is missing complexity buckets: {', '.join(missing)}")

        names.append(display_name)
        rows.append([float(buckets[key][METRIC_KEY]) for key, _ in HOP_BUCKETS])

        # Bucket sizes come from the per-question rows; they are identical across
        # models, so the last model read simply confirms the counts.
        per_question_path = summary_path.with_name("task3_per_question.json")
        with per_question_path.open(encoding="utf-8") as handle:
            per_question = json.load(handle)
        tally = Counter(row.get("query_complexity") for row in per_question)
        counts = {key: int(tally.get(key, 0)) for key, _ in HOP_BUCKETS}

    return names, rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figure-width", type=float, default=7.2, help="inches")
    parser.add_argument("--figure-height", type=float, default=3.3, help="inches")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42  # embed TrueType so the PDF stays editable
    plt.rcParams["svg.fonttype"] = "none"

    names, rows, counts = collect_hop_scores(args.eval_dir)

    count_note = " · ".join(f"{label} n={counts[key]}" for key, label in HOP_BUCKETS)
    title = "Task 3: Answer F1 by query complexity"
    subtitle = f"Macro answer F1 over {sum(counts.values())} questions ({count_note}); higher is better"

    written = save(
        build_single_panel(
            names,
            rows,
            HOP_BUCKETS,
            title,
            subtitle,
            args.figure_width,
            args.figure_height,
            group_fill=HOP_GROUP_FILL,
            y_top=HOP_Y_TOP,
            value_size=8.0,
        ),
        args.output_dir,
        "task3_hop_f1_bars",
        args.dpi,
    )

    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
