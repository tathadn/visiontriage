"""Grouped bar chart of per-bug-type accuracy for Configs B, C, D.

Reads ``results/per_bug_type_summary.json`` (produced by
``scripts/per_bug_type_summary.py``). Per-bug-type accuracy equals
per-severity recall because each injected bug type maps to exactly one
severity in the synthetic dataset.

Output:
    results/figures/per_bug_type_accuracy.png

Usage:
    python scripts/plot_per_bug_type.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = PROJECT_ROOT / "results" / "per_bug_type_summary.json"
OUT_PATH = PROJECT_ROOT / "results" / "figures" / "per_bug_type_accuracy.png"

CONFIGS_TO_PLOT: list[tuple[str, str]] = [
    ("B", "config_B"),
    ("C", "config_C"),
    ("D", "config_D"),
]


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"{SUMMARY_PATH} not found. Run scripts/per_bug_type_summary.py first."
        )
    data = json.loads(SUMMARY_PATH.read_text())
    bug_to_sev: dict[str, str] = data["_meta"]["bug_type_to_severity"]
    bug_types = list(bug_to_sev.keys())

    values = np.zeros((len(CONFIGS_TO_PLOT), len(bug_types)))
    for i, (_, key) in enumerate(CONFIGS_TO_PLOT):
        per_bug = data.get(key, {}).get("per_bug_type_accuracy", {})
        for j, bt in enumerate(bug_types):
            values[i, j] = float(per_bug.get(bt, 0.0))

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(bug_types))
    bar_width = 0.26
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = plt.get_cmap("tab10").colors

    for i, (label, _) in enumerate(CONFIGS_TO_PLOT):
        offset = (i - (len(CONFIGS_TO_PLOT) - 1) / 2) * bar_width
        bars = ax.bar(x + offset, values[i], width=bar_width,
                      label=f"Config {label}", color=colors[i])
        for b, v in zip(bars, values[i]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    xticklabels = [f"{bt}\n({bug_to_sev[bt]})" for bt in bug_types]
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel("Accuracy (= per-severity recall)")
    ax.set_ylim(0, 1.1)
    ax.set_title("Per-bug-type accuracy — Configs B, C, D on synthetic test split")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
