"""Plots the GPU work per step by part of the model, for versions A and C at batch 8, from the two profiles.

    python gate6/plot_gpu_work.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
VERSIONS = {"A: padded": ("gate3/base_breakdown.json", "#a3a3a3"), "C: packed": ("gate5/breakdown_c-x8.json", "#257de0")}
PARTS = {"Attention": ["attention"], "MLP": ["mlp"], "Optimizer and clipping": ["optimizer", "gradient clipping"]}


def milliseconds(path: str) -> dict[str, float]:
    result = json.loads((ROOT / path).read_text())
    # Both profiles record the same three steps.
    each = {name: share * result["gpu_ms_all_steps"] / 3 for name, share in result["by_part"].items()}
    grouped = {label: sum(each.pop(name) for name in names) for label, names in PARTS.items()}
    return grouped | {"Everything else": sum(each.values())}


plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
figure, axes = plt.subplots(figsize=(10, 4.4), dpi=160)
axes.set_axisbelow(True)
axes.grid(axis="x", color=GRID, linewidth=0.8)
for offset, (name, (path, color)) in zip((-0.19, 0.19), VERSIONS.items(), strict=True):
    values = milliseconds(path)
    rows = [index + offset for index in range(len(values))]
    axes.barh(rows, values.values(), height=0.35, color=color, label=f"{name}, {sum(values.values()):.0f} ms in all")
    for row, value in zip(rows, values.values(), strict=True):
        axes.text(value + 5, row, f"{value:.0f}", color=INK, fontsize=10, va="center")
axes.set_yticks(range(len(values)), values)
axes.invert_yaxis()
axes.set_xlim(0, 480)
axes.set_xlabel("Milliseconds of GPU work per training step", color=MUTED)
axes.tick_params(colors=MUTED, length=0)
axes.tick_params(axis="y", labelcolor=INK, labelsize=11)
for side in ("top", "right", "bottom"):
    axes.spines[side].set_visible(False)
axes.spines["left"].set_color(GRID)
axes.legend(frameon=False, loc="lower right", fontsize=11, labelcolor=INK)
figure.text(0.02, 0.93, "GPU work per step at batch 8, before and after", color=INK, fontsize=14, weight="bold")
figure.tight_layout(rect=(0, 0, 1, 0.92))
figure.savefig(ROOT / "gate6/gpu_work.png")
