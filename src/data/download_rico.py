"""Download Rico screenshots with view hierarchies and filter for interactive-rich UIs."""

import argparse
import gc
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from PIL import Image

from src.utils import load_config, setup_logging

logger = setup_logging("download_rico")


def flatten_elements(activity: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten root + per-child subtree parallel arrays into one element list (native coords)."""
    root = activity["root"]
    elements: list[dict[str, Any]] = [{
        "bounds": list(root.get("bounds") or []),
        "klass": root.get("klass") or "",
        "clickable": bool(root.get("clickable", False)),
        "resource_id": root.get("resource_id") or "",
        "visible_to_user": bool(root.get("visible_to_user", True)),
    }]

    for subtree in activity.get("children") or []:
        bounds_list = subtree.get("bounds") or []
        klass_list = subtree.get("klass") or []
        clickable_list = subtree.get("clickable") or []
        rid_list = subtree.get("resource_id") or []
        vis_list = subtree.get("visible_to_user") or []
        n = min(
            len(bounds_list),
            len(klass_list),
            len(clickable_list),
        )
        for i in range(n):
            elements.append({
                "bounds": list(bounds_list[i] or []),
                "klass": klass_list[i] or "",
                "clickable": bool(clickable_list[i]),
                "resource_id": rid_list[i] if i < len(rid_list) and rid_list[i] else "",
                "visible_to_user": bool(vis_list[i]) if i < len(vis_list) else True,
            })
    return elements


def normalize_elements(
    elements: list[dict[str, Any]],
    img_width: int,
    img_height: int,
) -> tuple[list[dict[str, Any]], float, float]:
    """Rescale native-coord bboxes to image pixel space, clip, and drop degenerate/off-screen.

    The root element's bounds define the native coordinate space (typically 1440x2560).
    Returns (cleaned_elements, scale_x, scale_y). The root DecorView is dropped from output.
    """
    if not elements:
        return [], 1.0, 1.0

    root_bounds = elements[0].get("bounds") or []
    if len(root_bounds) == 4 and root_bounds[2] > root_bounds[0] and root_bounds[3] > root_bounds[1]:
        native_w = root_bounds[2] - root_bounds[0]
        native_h = root_bounds[3] - root_bounds[1]
        scale_x = img_width / native_w
        scale_y = img_height / native_h
    else:
        scale_x = 1.0
        scale_y = 1.0

    out: list[dict[str, Any]] = []
    for e in elements[1:]:
        b = e["bounds"]
        if len(b) != 4:
            continue
        x1 = max(0, min(img_width, int(round(b[0] * scale_x))))
        y1 = max(0, min(img_height, int(round(b[1] * scale_y))))
        x2 = max(0, min(img_width, int(round(b[2] * scale_x))))
        y2 = max(0, min(img_height, int(round(b[3] * scale_y))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        out.append({
            "bounds": [x1, y1, x2, y2],
            "klass": e["klass"],
            "clickable": e["clickable"],
            "resource_id": e["resource_id"],
            "visible_to_user": e["visible_to_user"],
        })
    return out, scale_x, scale_y


def count_interactive(
    elements: list[dict[str, Any]],
    interactive_substrings: list[str],
) -> int:
    """Count visible, non-degenerate elements that are clickable or match an interactive class."""
    n = 0
    for e in elements:
        if not e["visible_to_user"]:
            continue
        b = e["bounds"]
        if len(b) != 4 or b[2] <= b[0] or b[3] <= b[1]:
            continue
        if e["clickable"] or any(sub in e["klass"] for sub in interactive_substrings):
            n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--target-count", type=int, default=None)
    parser.add_argument("--no-cleanup", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Load dataset and print schema only")
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent.parent.parent

    if args.target_count is not None:
        config["target_count"] = args.target_count

    output_dir = project_root / config["output_dir"]
    stats_dir = project_root / config["stats_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Loading dataset %s (config=%s, split=%s)...",
        config["dataset_name"],
        config["dataset_config"],
        config["split"],
    )
    ds = load_dataset(
        config["dataset_name"],
        config["dataset_config"],
        split=config["split"],
    )
    logger.info("Loaded %d examples", len(ds))

    if args.dry_run:
        logger.info("Dry run — features: %s", ds.features)
        return

    shuffle_seed = config.get("shuffle_seed", 42)
    logger.info("Shuffling with seed %d...", shuffle_seed)
    ds = ds.shuffle(seed=shuffle_seed)

    target = int(config["target_count"])
    min_interactive = int(config["min_interactive_elements"])
    interactive_substrings = list(config["interactive_class_substrings"])
    quality = int(config.get("image_quality", 90))

    kept = 0
    scanned = 0
    errors = 0
    index_rows: list[dict[str, Any]] = []
    package_counts: Counter[str] = Counter()
    interactive_distribution: list[int] = []
    seen_ids: set[str] = set()

    for i, ex in enumerate(ds):
        scanned += 1
        if kept >= target:
            break
        try:
            activity = ex["activity"]
            raw_elements = flatten_elements(activity)

            img: Image.Image = ex["screenshot"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            width, height = img.size

            elements, scale_x, scale_y = normalize_elements(raw_elements, width, height)
            n_interactive = count_interactive(elements, interactive_substrings)
            if n_interactive < min_interactive:
                continue

            raw_id = ex.get("request_id") or f"ex{i:06d}"
            rico_id = str(raw_id).replace("/", "_").replace("\\", "_")
            if rico_id in seen_ids:
                rico_id = f"{rico_id}_{i}"
            seen_ids.add(rico_id)

            img_path = output_dir / f"{rico_id}.jpg"
            img.save(img_path, "JPEG", quality=quality)

            root = activity.get("root") or {}
            activity_name = ex.get("activity_name") or ""
            package = root.get("package") or ""
            if not package and "/" in activity_name:
                package = activity_name.split("/", 1)[0]

            normalized = {
                "rico_id": rico_id,
                "activity_name": activity_name,
                "package": package,
                "width": width,
                "height": height,
                "scale_x": scale_x,
                "scale_y": scale_y,
                "is_keyboard_deployed": bool(ex.get("is_keyboard_deployed", False)),
                "n_interactive": n_interactive,
                "elements": elements,
            }
            json_path = output_dir / f"{rico_id}.json"
            with json_path.open("w") as f:
                json.dump(normalized, f)

            index_rows.append({
                "rico_id": rico_id,
                "activity_name": normalized["activity_name"],
                "package": package,
                "n_interactive": n_interactive,
                "width": width,
                "height": height,
                "n_elements": len(elements),
            })
            package_counts[package] += 1
            interactive_distribution.append(n_interactive)
            kept += 1

            if kept % 100 == 0:
                logger.info("Progress: kept %d / %d (scanned %d)", kept, target, scanned)
        except Exception as e:
            errors += 1
            if errors <= 10:
                logger.warning("Skipping example %d: %s", i, e)
            continue

    logger.info("Done. kept=%d scanned=%d errors=%d", kept, scanned, errors)

    if index_rows:
        table = pa.Table.from_pylist(index_rows)
        pq.write_table(table, output_dir / "index.parquet")
        logger.info("Index written: %s", output_dir / "index.parquet")

    n = len(interactive_distribution)
    stats = {
        "dataset": config["dataset_name"],
        "config": config["dataset_config"],
        "split": config["split"],
        "scanned": scanned,
        "kept": kept,
        "errors": errors,
        "target": target,
        "min_interactive_elements": min_interactive,
        "interactive_distribution": {
            "mean": sum(interactive_distribution) / n if n else 0,
            "min": min(interactive_distribution) if n else 0,
            "max": max(interactive_distribution) if n else 0,
        },
        "n_unique_packages": len(package_counts),
        "top_packages": dict(package_counts.most_common(20)),
    }
    stats_path = stats_dir / "rico_screenshots_stats.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Stats saved: %s", stats_path)

    del ds
    gc.collect()

    if not args.no_cleanup and config.get("cleanup_hf_cache_after", False):
        hf_home = Path(os.environ.get(
            "HF_HOME",
            str(Path.home() / ".cache" / "huggingface"),
        ))
        repo_name = config["dataset_name"]
        owner, _, name = repo_name.partition("/")

        arrow_root = hf_home / "datasets"
        hub_root = hf_home / "hub"
        targets: list[Path] = []
        if arrow_root.exists():
            for child in arrow_root.iterdir():
                low = child.name.lower()
                if low.startswith(f"{owner.lower()}___") and name.lower() in low:
                    targets.append(child)
        if hub_root.exists():
            for child in hub_root.iterdir():
                if child.name.lower() == f"datasets--{owner.lower()}--{name.lower()}":
                    targets.append(child)

        for cache_path in targets:
            size_gb = sum(
                f.stat().st_size for f in cache_path.rglob("*") if f.is_file()
            ) / 1e9
            logger.info("Removing HF cache: %s (%.2f GB)", cache_path, size_gb)
            shutil.rmtree(cache_path)
        logger.info("HF cache cleanup done (%d paths).", len(targets))


if __name__ == "__main__":
    main()
