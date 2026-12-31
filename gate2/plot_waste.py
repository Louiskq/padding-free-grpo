"""Holds the counted batches to the ones the Gate 0 benchmark trained, then plots the padded share of each batch.

    python gate2/plot_waste.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COUNTS = ROOT / "results/g2-count-padding/batches.json"
RECORDING = "results/g0-base-vs-base/compare/6144x{size}/base-1/recording.json"
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"


def main() -> None:
    counts, summary = json.loads(COUNTS.read_text()), {}
    for size, batches in counts.items():
        recording = json.loads((ROOT / RECORDING.format(size=size)).read_text())
        (trained,) = recording["batch_digests"].values()
        real = [sum(b["prompt_lengths"]) + sum(b["completion_lengths"]) for b in batches]
        if [b["digest"] for b in batches] != trained or real != recording["tokens_per_step_list"]:
            raise SystemExit(f"batch size {size}: these are not the batches the benchmark trained")
        cells = [len(b["prompt_lengths"]) * (b["prompt_width"] + b["completion_width"]) for b in batches]
        shares = [1 - r / c for r, c in zip(real, cells, strict=True)]
        summary[size] = {
            "batches_matching_the_benchmark": len(batches),
            "real_tokens": sum(real),
            "padding_tokens": sum(cells) - sum(real),
            "all_cells": sum(cells),
            "padding_share_overall": 1 - sum(real) / sum(cells),
            "padding_share_lowest": min(shares),
            "padding_share_highest": max(shares),
        }
        if size == "8":
            plot(shares, summary[size]["padding_share_overall"])
    (ROOT / "gate2/summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def plot(shares: list[float], overall: float) -> None:
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    figure, axes = plt.subplots(figsize=(10, 4.4), dpi=160)
    axes.set_axisbelow(True)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.bar(range(1, len(shares) + 1), [100 * s for s in shares], width=0.7, color=BLUE)
    axes.axhline(100 * overall, color=MUTED, linewidth=1.5, dashes=(4, 2.7))
    axes.text(101.5, 100 * overall, f"Overall\n{overall:.1%}", color=INK, fontsize=10, va="center")
    axes.set(xlim=(0, 101), ylim=(0, 100), xticks=[1, 20, 40, 60, 80, 100], yticks=range(0, 101, 20))
    axes.set_yticklabels([f"{tick}%" for tick in range(0, 101, 20)])
    axes.set_xlabel("Training step", color=MUTED)
    axes.tick_params(colors=MUTED, length=0)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    figure.text(0.065, 0.93, "Share of each batch that is padding", color=INK, fontsize=14, weight="bold")
    subtitle = "Qwen3-4B offline GRPO benchmark, 8 answers per batch, first 100 batches, questions and answers"
    figure.text(0.065, 0.875, subtitle, color=MUTED, fontsize=10)
    figure.subplots_adjust(left=0.065, right=0.91, top=0.83, bottom=0.13)
    figure.savefig(ROOT / "gate2/padding_waste.png", facecolor="white")


if __name__ == "__main__":
    main()
