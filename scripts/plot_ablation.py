"""Grouped bar chart of headline metrics across Configs A–E.

Reads ``results/config_*.json`` and plots binary accuracy, binary F1,
binary MCC, and multiclass accuracy side-by-side. Config A is drawn with
a hatch pattern because it was evaluated on a different test set
(eclipse_mozilla) than B/C/D/E (synthetic multimodal).

Output:
    results/figures/ablation_metrics.png

Usage:
    python scripts/plot_ablation.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_PATH = RESULTS_DIR / "figures" / "ablation_metrics.png"

CONFIGS: list[tuple[str, str, str, str]] = [
    # (label, json_file, testset_tag, hatch)
    ("A (text)", "config_a_text_baseline.json", "eclipse_mozilla", "//"),
    ("B (text synth)", "config_b_text_synthetic.json", "synthetic", ""),
    ("C (image)", "config_c_image_only.json", "synthetic", ""),
    ("D (multimodal)", "config_d_multimodal.json", "synthetic", ""),
    ("E (zero-shot)", "config_e_multimodal_zeroshot_test555.json", "synthetic", ""),
]

METRICS: list[tuple[str, tuple[str, str]]] = [
    ("Binary Acc", ("binary", "accuracy")),
    ("Binary F1", ("binary", "f1")),
    ("Binary MCC", ("binary", "mcc")),
    ("Multiclass Acc", ("multiclass", "accuracy")),
]


def get_value(data: dict, path: tuple[str, str]) -> float:
    section, key = path
    return float(data.get(section, {}).get(key, float("nan")))


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    values = np.full((len(CONFIGS), len(METRICS)), np.nan)
    for i, (_, fname, _, _) in enumerate(CONFIGS):
        p = RESULTS_DIR / fname
        if not p.exists():
            print(f"[ablation] missing: {p}")
            continue
        data = json.loads(p.read_text())
        for j, (_, path) in enumerate(METRICS):
            values[i, j] = get_value(data, path)

    x = np.arange(len(METRICS))
    bar_width = 0.16
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = plt.get_cmap("tab10").colors

    for i, (label, _, tag, hatch) in enumerate(CONFIGS):
        offset = (i - (len(CONFIGS) - 1) / 2) * bar_width
        bars = ax.bar(
            x + offset, values[i], width=bar_width,
            label=f"{label} [{tag}]",
            color=colors[i % len(colors)],
            hatch=hatch, edgecolor="black", linewidth=0.6,
        )
        for b, v in zip(bars, values[i]):
            if np.isnan(v):
                continue
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in METRICS])
    ax.set_ylabel("Score")
    ax.set_ylim(0, max(1.05, float(np.nanmax(values)) + 0.1))
    ax.set_title("Ablation across configurations (hatched = different test set)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=3, fontsize=8, frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
