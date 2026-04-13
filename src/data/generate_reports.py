"""Generate Bugzilla-style reports + zero-shot severity (Config E) for injected screenshots."""

import argparse
import gc
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from datasets import Dataset, DatasetDict
from PIL import Image
from qwen_vl_utils import process_vision_info
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from src.utils import cleanup_gpu, load_config, save_metrics, setup_logging

logger = setup_logging("generate_reports")

SEVERITY_LABELS = ["blocker", "critical", "major", "minor", "trivial"]


def parse_severity(text: str) -> str:
    t = text.strip().lower().strip('"').strip("'").strip()
    for label in SEVERITY_LABELS:
        if t == label:
            return label
    for label in sorted(SEVERITY_LABELS, key=len, reverse=True):
        if label in t:
            return label
    return "unknown"


def _to_list_of_str(v: Any) -> list[str]:
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, str):
        parts = [p.strip(" -*0123456789.)\t") for p in v.split("\n") if p.strip()]
        return [p for p in parts if p]
    return []


def parse_response(text: str) -> dict[str, Any]:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    start = t.find("{")
    end = t.rfind("}")
    if start >= 0 and end > start:
        candidate = t[start : end + 1]
        try:
            data = json.loads(candidate)
            raw_sev = str(data.get("severity", ""))
            return {
                "summary": str(data.get("summary", "")).strip(),
                "steps_to_reproduce": _to_list_of_str(data.get("steps_to_reproduce", [])),
                "actual_behavior": str(data.get("actual_behavior", "")).strip(),
                "expected_behavior": str(data.get("expected_behavior", "")).strip(),
                "severity_raw": raw_sev.strip(),
                "severity": parse_severity(raw_sev),
                "parse_method": "json",
            }
        except json.JSONDecodeError:
            pass

    def grab(key: str) -> str:
        m = re.search(rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"', t, re.IGNORECASE)
        return m.group(1).strip() if m else ""

    raw_sev = grab("severity")
    return {
        "summary": grab("summary"),
        "steps_to_reproduce": [],
        "actual_behavior": grab("actual_behavior") or grab("actual"),
        "expected_behavior": grab("expected_behavior") or grab("expected"),
        "severity_raw": raw_sev,
        "severity": parse_severity(raw_sev or t),
        "parse_method": "regex",
    }


def resize_image_cap(img: Image.Image, max_pixels: int) -> Image.Image:
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = (max_pixels / (w * h)) ** 0.5
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def build_messages(image: Image.Image, system_prompt: str, user_prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]


def load_model(model_name: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        quantization_config=bnb,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_name)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model.config.pad_token_id = processor.tokenizer.eos_token_id
    return model, processor


def generate_batch(
    model,
    processor,
    messages_batch: list[list[dict]],
    max_new_tokens: int,
) -> list[str]:
    texts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in messages_batch
    ]
    image_inputs, video_inputs = process_vision_info(messages_batch)
    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    gen = out_ids[:, inputs["input_ids"].shape[1] :]
    return processor.tokenizer.batch_decode(gen, skip_special_tokens=True)


def load_checkpoint(ckpt_path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if ckpt_path.exists():
        with ckpt_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[f"{rec['rico_id']}__{rec['bug_type']}"] = rec
    return done


def append_checkpoint(ckpt_path: Path, records: list[dict]) -> None:
    with ckpt_path.open("a") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def app_level_split(
    records: list[dict],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[int]]:
    by_pkg: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_pkg[r["package"]].append(i)

    packages = list(by_pkg.keys())
    rng = random.Random(seed)
    rng.shuffle(packages)

    n_total = len(records)
    target_train = int(round(n_total * train_ratio))
    target_val = int(round(n_total * val_ratio))

    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for pkg in packages:
        pkg_samples = by_pkg[pkg]
        if len(splits["train"]) + len(pkg_samples) <= target_train or not splits["train"]:
            splits["train"].extend(pkg_samples)
        elif len(splits["val"]) + len(pkg_samples) <= target_val or not splits["val"]:
            splits["val"].extend(pkg_samples)
        else:
            splits["test"].extend(pkg_samples)
    return splits


def to_binary(sev: str) -> int:
    if sev in {"blocker", "critical", "major"}:
        return 1
    if sev in {"minor", "trivial"}:
        return 0
    return -1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-split", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent.parent.parent

    input_dir = project_root / config["input_dir"]
    output_dir = project_root / config["output_dir"]
    raw_dir = project_root / config["raw_dir"]
    stats_dir = project_root / config["stats_dir"]
    results_dir = project_root / config["results_dir"]
    for d in (output_dir, raw_dir, stats_dir, results_dir):
        d.mkdir(parents=True, exist_ok=True)

    batch_size = args.batch_size or int(config.get("batch_size", 4))
    max_new_tokens = int(config.get("max_new_tokens", 300))
    max_image_pixels = int(config.get("max_image_pixels", 602112))
    checkpoint_every = int(config.get("checkpoint_every", 100))

    samples = pq.read_table(input_dir / "_index.parquet").to_pylist()
    if args.limit:
        samples = samples[: args.limit]
    logger.info("Found %d injected samples", len(samples))

    ckpt_path = raw_dir / "records.jsonl"
    done = load_checkpoint(ckpt_path)
    if done:
        logger.info("Resuming: %d samples already in checkpoint", len(done))
    pending = [s for s in samples if f"{s['rico_id']}__{s['bug_type']}" not in done]
    logger.info("Pending: %d samples, batch_size=%d", len(pending), batch_size)

    if pending:
        logger.info("Loading %s in 4-bit NF4...", config["model_name"])
        model, processor = load_model(config["model_name"])
        logger.info("Model loaded. VRAM: %.2f GB", torch.cuda.memory_allocated() / 1e9)

        system_prompt = config["system_prompt"]
        user_prompt = config["user_prompt"]

        buffer: list[dict] = []
        start_ts = time.time()
        processed = 0

        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start : batch_start + batch_size]
            messages_batch: list[list[dict]] = []
            for s in batch:
                img_path = input_dir / f"{s['rico_id']}__{s['bug_type']}" / "buggy.png"
                img = Image.open(img_path).convert("RGB")
                img = resize_image_cap(img, max_image_pixels)
                messages_batch.append(build_messages(img, system_prompt, user_prompt))

            try:
                responses = generate_batch(model, processor, messages_batch, max_new_tokens)
            except torch.cuda.OutOfMemoryError:
                logger.error("OOM at batch %d; consider lowering --batch-size", batch_start)
                torch.cuda.empty_cache()
                gc.collect()
                raise

            for s, response in zip(batch, responses):
                parsed = parse_response(response)
                record = {
                    "rico_id": s["rico_id"],
                    "bug_type": s["bug_type"],
                    "severity_true": s["severity"],
                    "severity_pred": parsed["severity"],
                    "severity_raw": parsed.get("severity_raw", ""),
                    "parse_method": parsed.get("parse_method", ""),
                    "summary": parsed["summary"],
                    "steps_to_reproduce": parsed["steps_to_reproduce"],
                    "actual_behavior": parsed["actual_behavior"],
                    "expected_behavior": parsed["expected_behavior"],
                    "package": s["package"],
                    "width": s["width"],
                    "height": s["height"],
                    "raw_response": response,
                }
                buffer.append(record)

            processed += len(batch)
            if len(buffer) >= checkpoint_every:
                append_checkpoint(ckpt_path, buffer)
                for r in buffer:
                    done[f"{r['rico_id']}__{r['bug_type']}"] = r
                elapsed = time.time() - start_ts
                rate = processed / max(elapsed, 1e-6)
                remaining = (len(pending) - processed) / max(rate, 1e-6)
                logger.info(
                    "Checkpoint: %d / %d done (%.1fs, %.2f s/sample, ETA %.1fmin)",
                    len(done), len(samples), elapsed,
                    1 / rate if rate > 0 else 0.0,
                    remaining / 60,
                )
                buffer.clear()

        if buffer:
            append_checkpoint(ckpt_path, buffer)
            for r in buffer:
                done[f"{r['rico_id']}__{r['bug_type']}"] = r
            buffer.clear()

        total_elapsed = time.time() - start_ts
        logger.info("Generation done in %.1fs (%.2f s/sample)",
                    total_elapsed, total_elapsed / max(processed, 1))

        logger.info("Freeing GPU memory...")
        del model, processor
        cleanup_gpu()
        logger.info("GPU freed: %.2f GB allocated", torch.cuda.memory_allocated() / 1e9)

    all_records = [
        done[f"{s['rico_id']}__{s['bug_type']}"]
        for s in samples
        if f"{s['rico_id']}__{s['bug_type']}" in done
    ]
    logger.info("Total records: %d / %d samples", len(all_records), len(samples))

    y_true = [r["severity_true"] for r in all_records]
    y_pred = [r["severity_pred"] for r in all_records]
    y_true_b = [to_binary(s) for s in y_true]
    y_pred_b = [to_binary(s) for s in y_pred]
    valid = [i for i, p in enumerate(y_pred_b) if p != -1]
    unknown = sum(1 for p in y_pred if p == "unknown")

    if valid:
        vt = [y_true_b[i] for i in valid]
        vp = [y_pred_b[i] for i in valid]
        binary_metrics = {
            "valid_samples": len(valid),
            "accuracy": accuracy_score(vt, vp),
            "precision": precision_score(vt, vp, zero_division=0),
            "recall": recall_score(vt, vp, zero_division=0),
            "f1": f1_score(vt, vp, zero_division=0),
            "mcc": matthews_corrcoef(vt, vp),
        }
    else:
        binary_metrics = {"valid_samples": 0}

    metrics = {
        "task": "config_e_multimodal_zeroshot",
        "model": config["model_name"],
        "test_size": len(all_records),
        "unknown_predictions": unknown,
        "prediction_distribution": dict(Counter(y_pred)),
        "ground_truth_distribution": dict(Counter(y_true)),
        "binary": binary_metrics,
        "multiclass": {
            "accuracy": accuracy_score(y_true, y_pred),
            "report": classification_report(
                y_true, y_pred,
                labels=SEVERITY_LABELS + ["unknown"],
                output_dict=True, zero_division=0,
            ),
        },
    }
    save_metrics(metrics, results_dir / "config_e_multimodal_zeroshot.json")
    logger.info("Config E metrics saved.")
    if valid:
        logger.info(
            "Binary — Acc: %.3f, F1: %.3f, MCC: %.3f (unknown: %d/%d)",
            binary_metrics["accuracy"],
            binary_metrics["f1"],
            binary_metrics["mcc"],
            unknown, len(all_records),
        )

    if not args.skip_split and all_records:
        logger.info("Creating 80/10/10 app-level split...")
        split_idx = app_level_split(
            all_records,
            float(config["train_ratio"]),
            float(config["val_ratio"]),
            float(config["test_ratio"]),
            int(config["split_seed"]),
        )

        def strip_raw(r: dict) -> dict:
            out = dict(r)
            out.pop("raw_response", None)
            return out

        ds_dict = {}
        for split_name, indices in split_idx.items():
            ds_dict[split_name] = Dataset.from_list(
                [strip_raw(all_records[i]) for i in indices]
            )
            pkgs = {all_records[i]["package"] for i in indices}
            sev_dist = Counter(all_records[i]["severity_true"] for i in indices)
            logger.info(
                "%s: %d samples, %d unique packages, severity=%s",
                split_name, len(indices), len(pkgs), dict(sev_dist),
            )
        DatasetDict(ds_dict).save_to_disk(str(output_dir))
        logger.info("Multimodal dataset saved to %s", output_dir)

    stats = {
        "total_records": len(all_records),
        "unknown_predictions": unknown,
        "bug_type_distribution": dict(Counter(r["bug_type"] for r in all_records)),
        "severity_true_distribution": dict(Counter(y_true)),
        "severity_pred_distribution": dict(Counter(y_pred)),
        "parse_method_counts": dict(Counter(r["parse_method"] for r in all_records)),
        "config_e_multiclass_acc": metrics["multiclass"]["accuracy"],
        "config_e_binary_acc": binary_metrics.get("accuracy"),
        "config_e_binary_f1": binary_metrics.get("f1"),
    }
    with (stats_dir / "multimodal_stats.json").open("w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Stats saved: %s", stats_dir / "multimodal_stats.json")


if __name__ == "__main__":
    main()
