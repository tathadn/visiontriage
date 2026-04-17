"""McNemar's test on paired per-sample predictions.

Compares binary correctness between pairs of configs (D vs B, C vs B) on
the synthetic multimodal test split. Requires per-sample prediction JSONLs
at ``results/predictions/<task>.jsonl`` with fields::

    {"rico_id": ..., "bug_type": ..., "severity_true": ..., "severity_pred": ...}

If those files are absent, run a GPU inference pass first (one forward pass
per adapter on the 555-sample test split).

Usage:
    python scripts/mcnemar_test.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from scipy.stats import binomtest, chi2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = PROJECT_ROOT / "results" / "predictions"
OUT_PATH = PROJECT_ROOT / "results" / "mcnemar.json"

TASKS: dict[str, str] = {
    "B": "config_b_text_synthetic",
    "C": "config_c_image_only",
    "D": "config_d_multimodal",
}

PAIRS: list[tuple[str, str]] = [("D", "B"), ("C", "B")]

CRITICAL_SEVERITIES = {"blocker", "critical", "major"}


def to_binary(severity: str) -> int:
    if severity in CRITICAL_SEVERITIES:
        return 1
    if severity in {"minor", "trivial"}:
        return 0
    return -1


def load_predictions(task_name: str) -> dict[str, dict]:
    path = PRED_DIR / f"{task_name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing prediction file: {path}\n"
            f"Generate with a GPU inference pass (loads adapter, runs test set, "
            f"writes JSONL of per-sample predictions)."
        )
    preds: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        preds[row["rico_id"]] = row
    return preds


def mcnemar(n01: int, n10: int) -> dict[str, float]:
    """Two-sided McNemar's test on discordant pair counts.

    Uses the exact binomial test when n01 + n10 < 25, otherwise the
    continuity-corrected chi-square approximation.
    """
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "n_discordant": 0,
                "statistic": 0.0, "p_value": 1.0, "method": "degenerate"}

    if n < 25:
        p = float(binomtest(min(n01, n10), n=n, p=0.5,
                            alternative="two-sided").pvalue)
        return {"n01": n01, "n10": n10, "n_discordant": n,
                "statistic": float(min(n01, n10)), "p_value": p,
                "method": "exact_binomial"}

    stat = (abs(n01 - n10) - 1) ** 2 / n
    p = float(chi2.sf(stat, df=1))
    return {"n01": n01, "n10": n10, "n_discordant": n,
            "statistic": float(stat), "p_value": p,
            "method": "chi2_continuity_corrected"}


def compare(pred_a: dict[str, dict], pred_b: dict[str, dict],
            mode: str) -> dict:
    """Run McNemar's for one pair under ``mode`` ∈ {'binary', 'multiclass'}."""
    common = sorted(set(pred_a) & set(pred_b))
    a_right = b_right = n01 = n10 = 0

    for rid in common:
        ra, rb = pred_a[rid], pred_b[rid]
        true_label = ra["severity_true"]
        if mode == "binary":
            true_bin = to_binary(true_label)
            a_ok = to_binary(ra["severity_pred"]) == true_bin and true_bin != -1
            b_ok = to_binary(rb["severity_pred"]) == true_bin and true_bin != -1
        else:
            a_ok = ra["severity_pred"] == true_label
            b_ok = rb["severity_pred"] == true_label

        if a_ok and not b_ok:
            n10 += 1
        elif b_ok and not a_ok:
            n01 += 1
        if a_ok:
            a_right += 1
        if b_ok:
            b_right += 1

    result = mcnemar(n01=n01, n10=n10)
    result["mode"] = mode
    result["n_common"] = len(common)
    result["model_a_accuracy"] = a_right / len(common) if common else math.nan
    result["model_b_accuracy"] = b_right / len(common) if common else math.nan
    return result


def main() -> None:
    try:
        preds = {k: load_predictions(task) for k, task in TASKS.items()}
    except FileNotFoundError as e:
        print(f"[mcnemar] cannot run: {e}")
        return

    report: dict = {"pairs": {}}
    lines = ["McNemar's test — per-sample paired predictions\n" + "=" * 52]

    for model_a, model_b in PAIRS:
        pair_key = f"{model_a}_vs_{model_b}"
        report["pairs"][pair_key] = {}
        lines.append(f"\n{model_a} vs {model_b}")
        for mode in ("binary", "multiclass"):
            r = compare(preds[model_a], preds[model_b], mode=mode)
            report["pairs"][pair_key][mode] = r
            lines.append(
                f"  [{mode}] n={r['n_common']}  "
                f"acc_{model_a}={r['model_a_accuracy']:.3f}  "
                f"acc_{model_b}={r['model_b_accuracy']:.3f}  "
                f"n01={r['n01']}  n10={r['n10']}  "
                f"p={r['p_value']:.4g}  ({r['method']})"
            )

    OUT_PATH.write_text(json.dumps(report, indent=2))
    print("\n".join(lines))
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()
