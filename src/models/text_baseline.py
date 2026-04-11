"""Zero-shot and QLoRA fine-tuned text-only severity classification."""

import argparse
import re
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

from src.utils import cleanup_gpu, load_config, save_metrics, setup_logging

logger = setup_logging("text_baseline")

SEVERITY_LABELS = ["blocker", "critical", "major", "minor", "trivial"]

ZEROSHOT_PROMPT = (
    "You are a software QA expert. Given the following bug report, "
    "classify its severity as one of: blocker, critical, major, minor, trivial.\n\n"
    "Summary: {summary}\n\n"
    "Respond with ONLY the severity label, nothing else."
)


def load_model_4bit(model_name: str) -> tuple:
    """Load model and processor in 4-bit quantization."""
    logger.info("Loading %s in 4-bit NF4", model_name)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    logger.info("Model loaded. VRAM used: %.1f GB",
                torch.cuda.memory_allocated() / 1e9)
    return model, processor


def parse_severity(text: str) -> str:
    """Extract severity label from model output."""
    text = text.strip().lower()
    for label in SEVERITY_LABELS:
        if label in text:
            return label
    return "unknown"


def to_binary(severity: str) -> int:
    """Map multi-class severity to binary."""
    if severity in {"blocker", "critical", "major"}:
        return 1
    if severity in {"minor", "trivial"}:
        return 0
    return -1


def run_zeroshot(config: dict) -> None:
    """Run zero-shot severity classification on test set."""
    project_root = Path(__file__).resolve().parent.parent.parent
    dataset_path = project_root / config["dataset_path"]
    output_path = project_root / config["output_path"]

    logger.info("Loading dataset from %s", dataset_path)
    ds = load_from_disk(str(dataset_path))
    test_ds = ds[config["split"]]
    logger.info("Test set size: %d", len(test_ds))

    model, processor = load_model_4bit(config["model_name"])

    predictions = []
    ground_truth_multi = []
    ground_truth_binary = []

    for i in range(0, len(test_ds), config["batch_size"]):
        batch = test_ds[i : i + config["batch_size"]]

        for summary, gt_severity, gt_binary in zip(
            batch["summary"], batch["severity"], batch["severity_binary"]
        ):
            prompt = ZEROSHOT_PROMPT.format(summary=summary)
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text_input = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(
                text=[text_input], return_tensors="pt", padding=True
            ).to(model.device)

            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                )
            generated_ids = output_ids[:, inputs["input_ids"].shape[1] :]
            response = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

            pred_severity = parse_severity(response)
            predictions.append(pred_severity)
            ground_truth_multi.append(gt_severity)
            ground_truth_binary.append(gt_binary)

        done = min(i + config["batch_size"], len(test_ds))
        if done % 500 < config["batch_size"] or done == len(test_ds):
            logger.info("Progress: %d/%d", done, len(test_ds))

    pred_binary = [to_binary(p) for p in predictions]
    valid_mask = [pb != -1 for pb in pred_binary]
    valid_pred_binary = [pb for pb, v in zip(pred_binary, valid_mask) if v]
    valid_gt_binary = [gb for gb, v in zip(ground_truth_binary, valid_mask) if v]

    unknown_count = sum(1 for p in predictions if p == "unknown")
    pred_distribution = Counter(predictions)

    metrics = {
        "task": "zeroshot_text_severity",
        "model": config["model_name"],
        "test_size": len(test_ds),
        "unknown_predictions": unknown_count,
        "prediction_distribution": dict(pred_distribution),
        "binary": {
            "valid_samples": len(valid_pred_binary),
            "accuracy": accuracy_score(valid_gt_binary, valid_pred_binary),
            "precision": precision_score(valid_gt_binary, valid_pred_binary, zero_division=0),
            "recall": recall_score(valid_gt_binary, valid_pred_binary, zero_division=0),
            "f1": f1_score(valid_gt_binary, valid_pred_binary, zero_division=0),
            "mcc": matthews_corrcoef(valid_gt_binary, valid_pred_binary),
        },
        "multiclass": {
            "accuracy": accuracy_score(ground_truth_multi, predictions),
            "report": classification_report(
                ground_truth_multi, predictions,
                labels=SEVERITY_LABELS + ["unknown"],
                output_dict=True, zero_division=0,
            ),
        },
    }

    save_metrics(metrics, output_path)
    logger.info("Results saved to %s", output_path)
    logger.info(
        "Binary — Acc: %.3f, F1: %.3f, MCC: %.3f (unknown: %d/%d)",
        metrics["binary"]["accuracy"],
        metrics["binary"]["f1"],
        metrics["binary"]["mcc"],
        unknown_count,
        len(test_ds),
    )

    del model, processor
    cleanup_gpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", type=str, default="zeroshot", choices=["zeroshot"])
    args = parser.parse_args()

    config = load_config(args.config)
    if args.mode == "zeroshot":
        run_zeroshot(config)


if __name__ == "__main__":
    main()
