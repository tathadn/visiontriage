"""Dump per-sample test-split predictions for Configs B, C, D and (re-)eval E.

Reuses the base-model loading logic from ``src.models.qlora_sft``. For each
requested config it:

  * Loads Qwen2.5-VL-7B-Instruct in 4-bit NF4.
  * Attaches the LoRA adapter (skipped for Config E — zero-shot).
  * Runs greedy generation on the 555-sample multimodal test split.
  * Writes ``results/predictions/<task>.jsonl`` with one JSON per row:
      ``{rico_id, bug_type, severity_true, severity_pred, severity_raw}``
  * For Config E, also writes
    ``results/config_e_multimodal_zeroshot_test555.json`` (aggregated
    metrics on the test split, separate from the full-5551 original).

Expected VRAM: ~30 GB. Set ``CUDA_VISIBLE_DEVICES=1`` before running.
Runtime: roughly 3 min per config on an H100, ~12-14 min for all four.

Usage (from project root):
    python scripts/dump_predictions.py                    # all: B C D E
    python scripts/dump_predictions.py --configs B D
    python scripts/dump_predictions.py --configs E        # just the E re-eval
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from peft import PeftModel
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
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.qlora_sft import (  # noqa: E402
    SEVERITY_LABELS,
    build_prompt,
    parse_severity,
    to_binary,
)
from src.utils import (  # noqa: E402
    cleanup_gpu,
    load_config,
    save_metrics,
    setup_logging,
)

logger = setup_logging("dump_preds")

SPECS: dict[str, dict] = {
    "B": {
        "task": "config_b_text_synthetic",
        "adapter": "models/config_b_text_synthetic",
        "format": "multi",
        "config_yaml": "configs/sft_config_b.yaml",
    },
    "C": {
        "task": "config_c_image_only",
        "adapter": "models/config_c_image_only",
        "format": "image_only",
        "config_yaml": "configs/sft_config_c.yaml",
    },
    "D": {
        "task": "config_d_multimodal",
        "adapter": "models/config_d_multimodal",
        "format": "multimodal",
        "config_yaml": "configs/sft_config_d.yaml",
    },
    "E": {
        # Zero-shot on the 555-sample test split, so numbers are comparable
        # to B/C/D (the original ran on the full 5551-sample injected set).
        "task": "config_e_multimodal_zeroshot_test555",
        "adapter": None,
        "format": "multimodal",
        "config_yaml": "configs/sft_config_d.yaml",
    },
}


def load_model_and_processor(
    model_name: str,
    adapter_path: str | None,
    dataset_format: str,
    image_cfg: dict,
):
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
    processor = AutoProcessor.from_pretrained(model_name)

    if dataset_format in ("image_only", "multimodal"):
        processor.image_processor.min_pixels = image_cfg.get(
            "min_pixels", 256 * 28 * 28
        )
        processor.image_processor.max_pixels = image_cfg.get(
            "max_pixels", 768 * 28 * 28
        )

    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model.config.pad_token_id = processor.tokenizer.eos_token_id

    if adapter_path is not None:
        if not Path(adapter_path).exists():
            raise FileNotFoundError(f"Adapter not found: {adapter_path}")
        logger.info("Attaching LoRA adapter from %s", adapter_path)
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, processor


def build_inputs(row, dataset_format, prompt, processor, injected_dir, model_device,
                 max_length: int = 2048):
    if dataset_format in ("image_only", "multimodal"):
        image_path = injected_dir / f"{row['rico_id']}__{row['bug_type']}" / "buggy.png"
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
        text_input = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        image_inputs, _ = process_vision_info(messages)
        return processor(
            text=[text_input], images=image_inputs,
            return_tensors="pt", padding=True,
        ).to(model_device)

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    text_input = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    return processor.tokenizer(
        text_input, return_tensors="pt", truncation=True, max_length=max_length,
    ).to(model_device)


def compute_metrics(preds: list[str], gts: list[str], task: str, model_name: str) -> dict:
    pred_bin = [to_binary(p) for p in preds]
    gt_bin = [to_binary(g) for g in gts]
    valid = [(p, g) for p, g in zip(pred_bin, gt_bin) if p != -1 and g != -1]
    vp = [v[0] for v in valid]
    vg = [v[1] for v in valid]
    return {
        "task": task,
        "model": model_name,
        "test_size": len(preds),
        "unknown_predictions": sum(1 for p in preds if p == "unknown"),
        "prediction_distribution": dict(Counter(preds)),
        "ground_truth_distribution": dict(Counter(gts)),
        "binary": {
            "valid_samples": len(vp),
            "accuracy": accuracy_score(vg, vp) if vp else 0.0,
            "precision": precision_score(vg, vp, zero_division=0) if vp else 0.0,
            "recall": recall_score(vg, vp, zero_division=0) if vp else 0.0,
            "f1": f1_score(vg, vp, zero_division=0) if vp else 0.0,
            "mcc": matthews_corrcoef(vg, vp) if vp else 0.0,
        },
        "multiclass": {
            "accuracy": accuracy_score(gts, preds),
            "report": classification_report(
                gts, preds,
                labels=SEVERITY_LABELS + ["unknown"],
                output_dict=True, zero_division=0,
            ),
        },
    }


def run_one(cfg_id: str, spec: dict) -> None:
    task = spec["task"]
    dataset_format = spec["format"]
    config = load_config(PROJECT_ROOT / spec["config_yaml"])

    model_name = config["model_name"]
    image_cfg = config.get("image", {})
    injected_dir = PROJECT_ROOT / config.get("injected_dir", "data/injected")
    dataset_path = PROJECT_ROOT / config.get("dataset_path", "data/multimodal")
    adapter_path = str(PROJECT_ROOT / spec["adapter"]) if spec["adapter"] else None

    logger.info(
        "[%s] task=%s format=%s adapter=%s",
        cfg_id, task, dataset_format, adapter_path or "(zero-shot)",
    )

    test_data = load_from_disk(str(dataset_path))["test"]
    model, processor = load_model_and_processor(
        model_name, adapter_path, dataset_format, image_cfg,
    )
    logger.info(
        "[%s] model ready. VRAM: %.1f GB  test_size=%d",
        cfg_id, torch.cuda.memory_allocated() / 1e9, len(test_data),
    )

    out_jsonl = PROJECT_ROOT / "results" / "predictions" / f"{task}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    preds: list[str] = []
    gts: list[str] = []

    with out_jsonl.open("w") as f:
        for i in range(len(test_data)):
            row = test_data[i]
            prompt = build_prompt(row, dataset_format)
            inputs = build_inputs(
                row, dataset_format, prompt, processor,
                injected_dir, model.device,
            )

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs, max_new_tokens=10, do_sample=False,
                )
            gen = out_ids[:, inputs["input_ids"].shape[1]:]
            raw = processor.tokenizer.decode(gen[0], skip_special_tokens=True)
            pred = parse_severity(raw)

            f.write(json.dumps({
                "rico_id": row["rico_id"],
                "bug_type": row["bug_type"],
                "severity_true": row["severity_true"],
                "severity_pred": pred,
                "severity_raw": raw.strip(),
            }) + "\n")

            preds.append(pred)
            gts.append(row["severity_true"])

            if (i + 1) % 50 == 0 or (i + 1) == len(test_data):
                logger.info("[%s] %d/%d", cfg_id, i + 1, len(test_data))

    logger.info("[%s] wrote %s", cfg_id, out_jsonl)

    # For Config E, persist aggregated metrics on the test split (the
    # original result JSON covers the full 5551-sample set).
    if cfg_id == "E":
        metrics_path = PROJECT_ROOT / "results" / f"{task}.json"
        save_metrics(compute_metrics(preds, gts, task, model_name), metrics_path)
        logger.info("[%s] wrote %s", cfg_id, metrics_path)

    del model
    del processor
    cleanup_gpu()
    logger.info(
        "[%s] done. Residual VRAM: %.2f GB",
        cfg_id, torch.cuda.memory_allocated() / 1e9,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--configs", nargs="+", default=["B", "C", "D", "E"],
        choices=list(SPECS),
        help="Which configs to dump predictions for (default: all).",
    )
    args = ap.parse_args()

    logger.info("Dumping predictions for: %s", " ".join(args.configs))
    for cfg_id in args.configs:
        run_one(cfg_id, SPECS[cfg_id])
    logger.info("All done. JSONLs in results/predictions/.")


if __name__ == "__main__":
    main()
