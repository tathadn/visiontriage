"""Per-bug-type accuracy summary from existing result JSONs.

Bug types and severities are 1-to-1 by construction (see
``src/data/inject_bugs.py``), so per-bug-type accuracy equals per-severity
recall in the existing ``results/*.json`` files — no new inference needed.

Usage:
    python scripts/per_bug_type_summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

BUG_TYPE_TO_SEVERITY: dict[str, str] = {
    "crash_dialog": "blocker",
    "occlude_element": "critical",
    "overlap_siblings": "major",
    "wrong_color": "minor",
    "subtle_offset": "trivial",
}

CONFIGS: list[tuple[str, str, str, bool]] = [
    # (id, file, description, has_bug_types)
    ("A", "config_a_text_baseline.json", "text-only, eclipse_mozilla", False),
    ("B", "config_b_text_synthetic.json", "text-only, synthetic", True),
    ("C", "config_c_image_only.json", "image-only", True),
    ("D", "config_d_multimodal.json", "multimodal", True),
    ("E", "config_e_multimodal_zeroshot.json", "zero-shot multimodal", True),
]


def load_recall_by_severity(path: Path) -> dict[str, float] | None:
    """Return per-severity recall; None if JSON lacks expected structure."""
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    report = data.get("multiclass", {}).get("report")
    if not report:
        return None
    return {
        sev: float(report[sev]["recall"])
        for sev in BUG_TYPE_TO_SEVERITY.values()
        if sev in report and isinstance(report[sev], dict)
    }


def format_table(rows: list[dict]) -> str:
    bug_types = list(BUG_TYPE_TO_SEVERITY.keys())
    header = ["config"] + [f"{bt}\n({BUG_TYPE_TO_SEVERITY[bt]})" for bt in bug_types]
    header_flat = ["config"] + bug_types
    widths = [max(len(str(r.get(c, ""))) for r in rows + [{c: c} for c in header_flat])
              for c in header_flat]
    widths = [max(w, 14) for w in widths]

    def fmt_row(cells: list[str]) -> str:
        return " | ".join(c.ljust(w) for c, w in zip(cells, widths))

    lines = [fmt_row(header_flat),
             fmt_row(["-" * w for w in widths])]
    for r in rows:
        lines.append(fmt_row([str(r.get(c, "—")) for c in header_flat]))
    return "\n".join(lines)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    results_dir = project_root / "results"
    out_path = results_dir / "per_bug_type_summary.json"

    summary: dict[str, dict] = {}
    table_rows: list[dict] = []

    for cfg_id, fname, desc, has_bug_types in CONFIGS:
        path = results_dir / fname
        entry: dict = {"file": fname, "description": desc}
        row: dict = {"config": f"{cfg_id} ({desc})"}

        if not has_bug_types:
            entry["status"] = "n/a"
            entry["note"] = (
                "eclipse_mozilla dataset has no injected bug_type field — "
                "per-bug-type accuracy is not defined for this config."
            )
            for bt in BUG_TYPE_TO_SEVERITY:
                row[bt] = "n/a"
            summary[f"config_{cfg_id}"] = entry
            table_rows.append(row)
            continue

        recall = load_recall_by_severity(path)
        if recall is None:
            entry["status"] = "missing or has no per-severity report"
            for bt in BUG_TYPE_TO_SEVERITY:
                row[bt] = "—"
        else:
            per_bug = {bt: recall[sev] for bt, sev in BUG_TYPE_TO_SEVERITY.items()
                       if sev in recall}
            entry["status"] = "ok"
            entry["per_bug_type_accuracy"] = per_bug
            entry["overall_multiclass_accuracy"] = json.loads(
                path.read_text()
            ).get("multiclass", {}).get("accuracy")
            for bt, acc in per_bug.items():
                row[bt] = f"{acc:.3f}"

        summary[f"config_{cfg_id}"] = entry
        table_rows.append(row)

    summary["_meta"] = {
        "bug_type_to_severity": BUG_TYPE_TO_SEVERITY,
        "note": "Per-bug-type accuracy equals per-severity recall because "
                "each injected bug type maps to exactly one severity "
                "(see src/data/inject_bugs.py).",
    }

    out_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved: {out_path}\n")
    print(format_table(table_rows))


if __name__ == "__main__":
    main()
