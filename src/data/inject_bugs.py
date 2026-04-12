"""Inject synthetic UI bugs into Rico screenshots for multimodal severity training."""

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from src.utils import load_config, setup_logging

logger = setup_logging("inject_bugs")

Element = dict[str, Any]
MutatorResult = tuple[Image.Image | None, dict[str, Any] | None]

DATA_KLASS_SUBSTRINGS = (
    "TextView", "ImageView", "ListView", "RecyclerView", "ViewPager", "WebView",
)


def load_fonts(paths: list[str]) -> dict[str, ImageFont.ImageFont]:
    """Try each font path in order; return body (16pt) and heading (22pt) fonts."""
    for p in paths:
        try:
            return {
                "body": ImageFont.truetype(p, 16),
                "heading": ImageFont.truetype(p, 22),
            }
        except (OSError, IOError):
            continue
    logger.warning("No system TTF font found; using PIL default (will look ugly).")
    default = ImageFont.load_default()
    return {"body": default, "heading": default}


def element_area(e: Element) -> int:
    b = e["bounds"]
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def is_visible(e: Element, min_pixels: int) -> bool:
    if not e.get("visible_to_user", True):
        return False
    b = e["bounds"]
    return (b[2] - b[0]) >= min_pixels and (b[3] - b[1]) >= min_pixels


def clickable_elements(elements: list[Element], min_pixels: int) -> list[Element]:
    return [e for e in elements if e.get("clickable") and is_visible(e, min_pixels)]


def data_elements(
    elements: list[Element], min_pixels: int, screen_area: int
) -> list[Element]:
    out = []
    for e in elements:
        if not is_visible(e, min_pixels):
            continue
        if not any(k in e["klass"] for k in DATA_KLASS_SUBSTRINGS):
            continue
        if element_area(e) < 0.01 * screen_area:
            continue
        out.append(e)
    return out


def feasible_crash_dialog(d: dict) -> bool:
    return d["width"] >= 200 and d["height"] >= 300


def feasible_occlude(d: dict) -> bool:
    return len(data_elements(d["elements"], 20, d["width"] * d["height"])) > 0


def feasible_overlap(d: dict) -> bool:
    return len(clickable_elements(d["elements"], 20)) >= 2


def feasible_wrong_color(d: dict) -> bool:
    return len(clickable_elements(d["elements"], 20)) > 0


def feasible_subtle_offset(d: dict) -> bool:
    return any(is_visible(e, 40) and element_area(e) >= 400 for e in d["elements"])


FEASIBLE: dict[str, Callable[[dict], bool]] = {
    "crash_dialog": feasible_crash_dialog,
    "occlude_element": feasible_occlude,
    "overlap_siblings": feasible_overlap,
    "wrong_color": feasible_wrong_color,
    "subtle_offset": feasible_subtle_offset,
}


def mutate_crash_dialog(
    img: Image.Image, d: dict, rng: random.Random, fonts: dict
) -> MutatorResult:
    W, H = img.size
    base = img.convert("RGBA")
    dim = Image.new("RGBA", (W, H), (0, 0, 0, 120))
    base = Image.alpha_composite(base, dim)

    dw = int(W * 0.75)
    dh = int(H * 0.38)
    dx = (W - dw) // 2
    dy = (H - dh) // 2

    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle(
        [dx, dy, dx + dw, dy + dh],
        radius=18, fill=(255, 255, 255, 255),
        outline=(160, 160, 160, 255), width=2,
    )
    pkg = d.get("package") or "app"
    title = f"Unfortunately, {pkg} has stopped."
    stack = [
        "java.lang.NullPointerException",
        "  at android.os.Handler.dispatchMessage(Handler.java:110)",
        "  at android.os.Looper.loop(Looper.java:193)",
        "  at android.app.ActivityThread.main(ActivityThread.java:5292)",
        "  at java.lang.reflect.Method.invokeNative(Native Method)",
        "  at com.android.internal.os.ZygoteInit.main(ZygoteInit.java:618)",
    ]
    text_x = dx + 24
    text_y = dy + 22
    draw.text((text_x, text_y), title, fill=(20, 20, 20, 255), font=fonts["heading"])
    text_y += 44
    for line in stack:
        draw.text((text_x, text_y), line, fill=(170, 30, 30, 255), font=fonts["body"])
        text_y += 22
        if text_y > dy + dh - 28:
            break

    out = base.convert("RGB")
    meta = {
        "bug_type": "crash_dialog",
        "severity": "blocker",
        "mutation_bbox": [dx, dy, dx + dw, dy + dh],
        "mutated_elements": [],
    }
    return out, meta


def mutate_occlude(
    img: Image.Image, d: dict, rng: random.Random, fonts: dict
) -> MutatorResult:
    W, H = img.size
    candidates = data_elements(d["elements"], 20, W * H)
    if not candidates:
        return None, None
    target = rng.choice(candidates)
    x1, y1, x2, y2 = target["bounds"]
    pad = 4
    bx1 = max(0, x1 - pad)
    by1 = max(0, y1 - pad)
    bx2 = min(W, x2 + pad)
    by2 = min(H, y2 + pad)
    border = img.crop((bx1, by1, bx2, by2)).resize((1, 1))
    fill = border.getpixel((0, 0))
    if isinstance(fill, int):
        fill = (fill, fill, fill)
    else:
        fill = tuple(fill[:3])

    out = img.copy()
    ImageDraw.Draw(out).rectangle([x1, y1, x2, y2], fill=fill)
    meta = {
        "bug_type": "occlude_element",
        "severity": "critical",
        "mutation_bbox": [x1, y1, x2, y2],
        "mutated_elements": [target["klass"]],
    }
    return out, meta


def mutate_overlap(
    img: Image.Image, d: dict, rng: random.Random, fonts: dict
) -> MutatorResult:
    W, H = img.size
    clicks = clickable_elements(d["elements"], 20)
    if len(clicks) < 2:
        return None, None
    candidates = list(clicks)
    rng.shuffle(candidates)
    for target in candidates:
        x1, y1, x2, y2 = target["bounds"]
        w = x2 - x1
        h = y2 - y1
        max_right = W - (x1 + w)
        max_left = x1
        if max_right >= max(20, w // 4):
            shift = min(max_right, max(w // 2, 30))
        elif max_left >= max(20, w // 4):
            shift = -min(max_left, max(w // 2, 30))
        else:
            continue
        new_x = x1 + shift
        src = img.crop((x1, y1, x2, y2))
        out = img.copy()
        out.paste(src, (new_x, y1))
        meta = {
            "bug_type": "overlap_siblings",
            "severity": "major",
            "mutation_bbox": [new_x, y1, new_x + w, y1 + h],
            "mutated_elements": [target["klass"]],
        }
        return out, meta
    return None, None


def mutate_wrong_color(
    img: Image.Image, d: dict, rng: random.Random, fonts: dict
) -> MutatorResult:
    clicks = clickable_elements(d["elements"], 20)
    if not clicks:
        return None, None
    target = rng.choice(clicks)
    x1, y1, x2, y2 = target["bounds"]
    crop = img.crop((x1, y1, x2, y2)).convert("RGB")
    hsv = crop.convert("HSV")
    arr = np.asarray(hsv, dtype=np.int32).copy()
    arr[..., 0] = (arr[..., 0] + 85) % 256
    shifted = Image.fromarray(arr.astype(np.uint8), "HSV").convert("RGB")
    out = img.copy()
    out.paste(shifted, (x1, y1))
    meta = {
        "bug_type": "wrong_color",
        "severity": "minor",
        "mutation_bbox": [x1, y1, x2, y2],
        "mutated_elements": [target["klass"]],
    }
    return out, meta


def mutate_subtle_offset(
    img: Image.Image, d: dict, rng: random.Random, fonts: dict
) -> MutatorResult:
    W, H = img.size
    candidates = [
        e for e in d["elements"]
        if is_visible(e, 40) and element_area(e) >= 400
    ]
    if not candidates:
        return None, None
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    for target in shuffled:
        x1, y1, x2, y2 = target["bounds"]
        w, h = x2 - x1, y2 - y1
        for off_x, off_y in ((2, 2), (-2, -2), (2, -2), (-2, 2)):
            new_x = x1 + off_x
            new_y = y1 + off_y
            if new_x < 0 or new_y < 0:
                continue
            if new_x + w > W or new_y + h > H:
                continue

            crop = img.crop((x1, y1, x2, y2))
            bx = max(0, min(W - 1, x1 - 1))
            by = max(0, min(H - 1, y1 - 1))
            fill = img.getpixel((bx, by))
            if isinstance(fill, int):
                fill = (fill, fill, fill)
            else:
                fill = tuple(fill[:3])

            out = img.copy()
            ImageDraw.Draw(out).rectangle([x1, y1, x2, y2], fill=fill)
            out.paste(crop, (new_x, new_y))

            shadow = Image.new("RGBA", (w, h), (0, 0, 0, 60))
            shadow = shadow.filter(ImageFilter.GaussianBlur(1.5))
            out_rgba = out.convert("RGBA")
            out_rgba.paste(shadow, (new_x + 1, new_y + 1), shadow)
            out = out_rgba.convert("RGB")

            meta = {
                "bug_type": "subtle_offset",
                "severity": "trivial",
                "mutation_bbox": [new_x, new_y, new_x + w, new_y + h],
                "mutated_elements": [target["klass"]],
            }
            return out, meta
    return None, None


MUTATORS: dict[str, Callable] = {
    "crash_dialog": mutate_crash_dialog,
    "occlude_element": mutate_occlude,
    "overlap_siblings": mutate_overlap,
    "wrong_color": mutate_wrong_color,
    "subtle_offset": mutate_subtle_offset,
}


def plan_assignments(
    index_rows: list[dict],
    target_counts: dict[str, int],
    hierarchies: dict[str, dict],
    package_cap: int,
    rng_seed: int,
) -> list[tuple[str, str]]:
    pkg_of: dict[str, str] = {r["rico_id"]: r.get("package") or "" for r in index_rows}
    all_ids = [r["rico_id"] for r in index_rows]

    eligible: dict[str, list[str]] = {}
    for idx, bt in enumerate(sorted(target_counts.keys())):
        ids = [rid for rid in all_ids if FEASIBLE[bt](hierarchies[rid])]
        local_rng = random.Random(rng_seed + idx * 7919)
        local_rng.shuffle(ids)
        eligible[bt] = ids

    used_pairs: set[tuple[str, str]] = set()
    package_used: Counter = Counter()
    assignments: list[tuple[str, str]] = []
    cursors: dict[str, int] = {bt: 0 for bt in target_counts}
    remaining = dict(target_counts)
    bt_order = list(target_counts.keys())

    while sum(remaining.values()) > 0:
        any_progress = False
        for bt in bt_order:
            if remaining[bt] <= 0:
                continue
            pool = eligible[bt]
            while cursors[bt] < len(pool):
                rid = pool[cursors[bt]]
                cursors[bt] += 1
                if (rid, bt) in used_pairs:
                    continue
                pkg = pkg_of[rid]
                if pkg and package_used[pkg] >= package_cap:
                    continue
                assignments.append((rid, bt))
                used_pairs.add((rid, bt))
                package_used[pkg] += 1
                remaining[bt] -= 1
                any_progress = True
                break
        if not any_progress:
            break

    return assignments


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--target-total", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent.parent.parent

    if args.target_total is not None:
        config["target_total"] = args.target_total

    rico_dir = project_root / config["rico_dir"]
    output_dir = project_root / config["output_dir"]
    stats_dir = project_root / config["stats_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    index_path = rico_dir / "index.parquet"
    index_rows = pq.read_table(index_path).to_pylist()
    logger.info("Loaded %d Rico screenshots", len(index_rows))

    logger.info("Loading hierarchies...")
    hierarchies: dict[str, dict] = {}
    for r in index_rows:
        with (rico_dir / f"{r['rico_id']}.json").open() as f:
            hierarchies[r["rico_id"]] = json.load(f)

    target_total = int(config["target_total"])
    priors = config["severity_priors"]
    bug_to_sev = config["bug_type_to_severity"]
    sev_to_bug = {v: k for k, v in bug_to_sev.items()}
    target_counts: dict[str, int] = {
        bt: int(round(priors[sev] * target_total))
        for bt, sev in bug_to_sev.items()
    }
    drift = target_total - sum(target_counts.values())
    if drift:
        largest = max(target_counts, key=target_counts.get)
        target_counts[largest] += drift
    logger.info("Target counts: %s (sum %d)", target_counts, sum(target_counts.values()))

    logger.info("Planning assignments...")
    assignments = plan_assignments(
        index_rows,
        target_counts,
        hierarchies,
        int(config["package_cap"]),
        int(config["rng_seed"]),
    )
    plan_counts = Counter(bt for _, bt in assignments)
    logger.info("Planned %d assignments: %s", len(assignments), dict(plan_counts))
    shortfall = {
        bt: target_counts[bt] - plan_counts.get(bt, 0) for bt in target_counts
    }
    if any(v > 0 for v in shortfall.values()):
        logger.warning(
            "Planning shortfall: %s",
            {k: v for k, v in shortfall.items() if v > 0},
        )

    fonts = load_fonts(list(config["mono_font_paths"]))

    logger.info("Executing mutations...")
    start_ts = time.time()
    succeeded: list[dict] = []
    skip_reasons: Counter = Counter()

    for i, (rid, bug_type) in enumerate(assignments):
        d = hierarchies[rid]
        img_path = rico_dir / f"{rid}.jpg"
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            skip_reasons[f"load_error:{type(e).__name__}"] += 1
            continue

        seed_key = f"{rid}__{bug_type}__{config['rng_seed']}"
        seed_int = int(hashlib.sha256(seed_key.encode()).hexdigest()[:15], 16)
        rng = random.Random(seed_int)

        try:
            mutated, meta = MUTATORS[bug_type](img, d, rng, fonts)
        except Exception as e:
            skip_reasons[f"mutator_error:{bug_type}:{type(e).__name__}"] += 1
            logger.warning("Mutator error %s on %s: %s", bug_type, rid, e)
            continue

        if mutated is None:
            skip_reasons[f"no_target:{bug_type}"] += 1
            continue

        sample_dir = output_dir / f"{rid}__{bug_type}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        mutated.save(sample_dir / "buggy.png", "PNG")

        record = {
            "rico_id": rid,
            "bug_type": bug_type,
            "severity": meta["severity"],
            "mutation_bbox": meta["mutation_bbox"],
            "mutated_elements": meta["mutated_elements"],
            "rng_seed": seed_int,
            "package": d.get("package") or "",
            "width": d["width"],
            "height": d["height"],
        }
        with (sample_dir / "metadata.json").open("w") as f:
            json.dump(record, f, indent=2)
        succeeded.append(record)

        if (i + 1) % 500 == 0:
            logger.info(
                "Progress: %d / %d processed, %d succeeded, %d skipped",
                i + 1, len(assignments), len(succeeded), sum(skip_reasons.values()),
            )

    elapsed = time.time() - start_ts
    logger.info(
        "Done. succeeded=%d skipped=%d elapsed=%.1fs",
        len(succeeded), sum(skip_reasons.values()), elapsed,
    )
    if skip_reasons:
        logger.info("Skip reasons: %s", dict(skip_reasons))

    if succeeded:
        idx_records = []
        for r in succeeded:
            idx_records.append({
                "rico_id": r["rico_id"],
                "bug_type": r["bug_type"],
                "severity": r["severity"],
                "package": r["package"],
                "width": r["width"],
                "height": r["height"],
                "mutation_bbox_json": json.dumps(r["mutation_bbox"]),
                "mutated_elements_json": json.dumps(r["mutated_elements"]),
                "rng_seed": r["rng_seed"],
            })
        pq.write_table(pa.Table.from_pylist(idx_records), output_dir / "_index.parquet")
        logger.info("Index written: %s", output_dir / "_index.parquet")

    gold_n = int(config.get("gold_review_size", 200))
    if succeeded and gold_n > 0:
        gold_rng = random.Random(int(config["rng_seed"]) + 1)
        idxs = gold_rng.sample(range(len(succeeded)), min(gold_n, len(succeeded)))
        idxs.sort()
        gold_path = output_dir / "_gold_review.csv"
        with gold_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "rico_id", "bug_type", "severity", "package",
                "buggy_path", "original_path", "reviewer_verdict", "notes",
            ])
            for idx in idxs:
                r = succeeded[idx]
                w.writerow([
                    r["rico_id"], r["bug_type"], r["severity"], r["package"],
                    f"data/injected/{r['rico_id']}__{r['bug_type']}/buggy.png",
                    f"data/rico_screenshots/{r['rico_id']}.jpg",
                    "", "",
                ])
        logger.info("Gold review CSV: %s (%d rows)", gold_path, len(idxs))

    severity_actual = Counter(r["severity"] for r in succeeded)
    package_counts_s = Counter(r["package"] for r in succeeded)
    stats = {
        "target_total": target_total,
        "planned": len(assignments),
        "succeeded": len(succeeded),
        "skipped": sum(skip_reasons.values()),
        "skip_reasons": dict(skip_reasons),
        "plan_shortfall": {k: v for k, v in shortfall.items() if v > 0},
        "severity_distribution_target": {
            s: int(round(p * target_total)) for s, p in priors.items()
        },
        "severity_distribution_actual": dict(severity_actual),
        "bug_type_distribution_actual": dict(Counter(r["bug_type"] for r in succeeded)),
        "n_unique_packages": len(package_counts_s),
        "top_packages": dict(package_counts_s.most_common(10)),
        "elapsed_seconds": round(elapsed, 1),
    }
    with (stats_dir / "injected_stats.json").open("w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Stats saved: %s", stats_dir / "injected_stats.json")


if __name__ == "__main__":
    main()
