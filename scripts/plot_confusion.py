"""Confusion matrices (binary + multiclass) for Configs B, C, D.

Requires per-sample prediction JSONLs at ``results/predictions/<task>.jsonl``
with fields::

    {"rico_id": ..., "bug_type": ..., "severity_true": ..., "severity_pred": ...}

If those files are absent, run a GPU inference pass first.

Outputs:
    results/figures/confusion_<task>_multiclass.png
    results/figures/confusion_<task>_binary.png

Usage:
    python scripts/plot_confusion.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "results" / "predictions"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

TASKS: dict[str, str] = {
    "B": "config_b_text_synthetic",
    "C": "config_c_image_only",
    "D": "config_d_multimodal",
}

SEVERITY_LABELS = ["blocker", "critical", "major", "minor", "trivial"]
MULTICLASS_LABELS = SEVERITY_LABELS + ["unknown"]
BINARY_LABELS = ["non-critical", "critical"]
CRITICAL_SEVERITIES = {"blocker", "critical", "major"}


def to_binary(severity: str) -> int:
    if severity in CRITICAL_SEVERITIES:
        return 1
    if severity in {"minor", "trivial"}:
        return 0
    return -1


def load_predictions(task_name: str) -> list[dict]:
    path = PRED_DIR / f"{task_name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {path}\n"
            f"Generate with a GPU inference pass on the test split."
        )
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def plot_matrix(cm: np.ndarray, labels: list[str], title: str,
                out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        per_task = {k: load_predictions(task) for k, task in TASKS.items()}
    except FileNotFoundError as e:
        print(f"[confusion] cannot run: {e}")
        return

    for cfg_id, rows in per_task.items():
        task_name = TASKS[cfg_id]
        y_true = [r["severity_true"] for r in rows]
        y_pred = [r["severity_pred"] for r in rows]

        cm_multi = confusion_matrix(y_true, y_pred, labels=MULTICLASS_LABELS)
        plot_matrix(
            cm_multi, MULTICLASS_LABELS,
            f"Confusion matrix — Config {cfg_id} ({task_name}) multiclass",
            FIG_DIR / f"confusion_{task_name}_multiclass.png",
        )

        y_true_bin, y_pred_bin = [], []
        for t, p in zip(y_true, y_pred):
            tb, pb = to_binary(t), to_binary(p)
            if tb == -1 or pb == -1:
                continue
            y_true_bin.append(tb)
            y_pred_bin.append(pb)

        cm_bin = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
        plot_matrix(
            cm_bin, BINARY_LABELS,
            f"Confusion matrix — Config {cfg_id} ({task_name}) binary",
            FIG_DIR / f"confusion_{task_name}_binary.png",
        )
        print(f"[{cfg_id}] wrote multiclass + binary matrices")

    print(f"\nFigures saved under: {FIG_DIR}")


if __name__ == "__main__":
    main()
