"""QLoRA SFT for severity classification using Qwen2.5-VL."""

import argparse
from collections import Counter
from pathlib import Path

import torch
from datasets import load_from_disk
from PIL import Image
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)

from src.utils import cleanup_gpu, load_config, save_metrics, setup_logging

logger = setup_logging("qlora_sft")

SEVERITY_LABELS = ["blocker", "critical", "major", "minor", "trivial"]

CLASSIFICATION_PROMPT = (
    "You are a software QA expert. Given the following bug report, "
    "classify its severity as one of: blocker, critical, major, minor, trivial.\n\n"
    "Summary: {summary}\n\n"
    "Respond with ONLY the severity label, nothing else."
)

CLASSIFICATION_PROMPT_MULTI = (
    "You are a software QA expert. Given the following bug report, "
    "classify its severity as one of: blocker, critical, major, minor, trivial.\n\n"
    "Summary: {summary}\n\n"
    "Steps to reproduce:\n{steps_to_reproduce}\n\n"
    "Actual behavior: {actual_behavior}\n\n"
    "Expected behavior: {expected_behavior}\n\n"
    "Respond with ONLY the severity label, nothing else."
)

CLASSIFICATION_PROMPT_IMAGE_ONLY = (
    "Classify the severity of the bug shown as one of: "
    "blocker, critical, major, minor, trivial."
)

CLASSIFICATION_PROMPT_MULTIMODAL = (
    "You are a software QA expert. You are given a screenshot of a buggy "
    "application and a text report describing the bug. "
    "Classify its severity as one of: blocker, critical, major, minor, trivial.\n\n"
    "Summary: {summary}\n\n"
    "Steps to reproduce:\n{steps_to_reproduce}\n\n"
    "Actual behavior: {actual_behavior}\n\n"
    "Expected behavior: {expected_behavior}\n\n"
    "Respond with ONLY the severity label, nothing else."
)


def _format_steps(steps) -> str:
    if isinstance(steps, list):
        return "\n".join(f"- {s}" for s in steps)
    return str(steps) if steps is not None else ""


def build_prompt(row: dict, dataset_format: str) -> str:
    """Build the classification prompt from a dataset row."""
    if dataset_format == "multi":
        return CLASSIFICATION_PROMPT_MULTI.format(
            summary=row.get("summary", ""),
            steps_to_reproduce=_format_steps(row.get("steps_to_reproduce")),
            actual_behavior=row.get("actual_behavior", ""),
            expected_behavior=row.get("expected_behavior", ""),
        )
    if dataset_format == "image_only":
        return CLASSIFICATION_PROMPT_IMAGE_ONLY
    if dataset_format == "multimodal":
        return CLASSIFICATION_PROMPT_MULTIMODAL.format(
            summary=row.get("summary", ""),
            steps_to_reproduce=_format_steps(row.get("steps_to_reproduce")),
            actual_behavior=row.get("actual_behavior", ""),
            expected_behavior=row.get("expected_behavior", ""),
        )
    return CLASSIFICATION_PROMPT.format(summary=row["summary"])


def format_sample(row: dict, severity: str, processor: AutoProcessor, dataset_format: str = "single") -> dict:
    """Format a single sample into chat messages for training."""
    prompt = build_prompt(row, dataset_format)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
        {"role": "assistant", "content": [{"type": "text", "text": severity}]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False)
    return {"text": text}


def parse_severity(text: str) -> str:
    """Extract severity label from model output."""
    text = text.strip().lower()
    for label in SEVERITY_LABELS:
        if label in text:
            return label
    return "unknown"


def to_binary(severity: str) -> int:
    if severity in {"blocker", "critical", "major"}:
        return 1
    if severity in {"minor", "trivial"}:
        return 0
    return -1


class ImageOnlySFTDataset(TorchDataset):
    """Dataset for image-only severity classification (loads images on the fly)."""

    def __init__(self, hf_dataset, injected_dir: Path, processor, max_length: int,
                 label_column: str):
        self.data = hf_dataset
        self.injected_dir = injected_dir
        self.processor = processor
        self.max_length = max_length
        self.label_column = label_column

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        rico_id = row["rico_id"]
        bug_type = row["bug_type"]
        severity = row[self.label_column]

        image_path = self.injected_dir / f"{rico_id}__{bug_type}" / "buggy.png"
        image = Image.open(image_path).convert("RGB")

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": CLASSIFICATION_PROMPT_IMAGE_ONLY},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": severity}]},
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False)
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text], images=image_inputs,
            padding="max_length", max_length=self.max_length,
            truncation=True, return_tensors="pt",
        )
        result = {}
        for k, v in inputs.items():
            if k == "image_grid_thw":
                result[k] = v          # keep (num_images, 3) for cat in collator
            else:
                result[k] = v.squeeze(0)

        labels = result["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        result["labels"] = labels
        return result


class MultimodalSFTDataset(TorchDataset):
    """Dataset for multimodal severity classification (image + text report)."""

    def __init__(self, hf_dataset, injected_dir: Path, processor, max_length: int,
                 label_column: str):
        self.data = hf_dataset
        self.injected_dir = injected_dir
        self.processor = processor
        self.max_length = max_length
        self.label_column = label_column

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data[idx]
        rico_id = row["rico_id"]
        bug_type = row["bug_type"]
        severity = row[self.label_column]

        image_path = self.injected_dir / f"{rico_id}__{bug_type}" / "buggy.png"
        image = Image.open(image_path).convert("RGB")

        prompt = build_prompt(row, "multimodal")

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]},
            {"role": "assistant", "content": [{"type": "text", "text": severity}]},
        ]

        text = self.processor.apply_chat_template(messages, tokenize=False)
        image_inputs, _ = process_vision_info(messages)

        inputs = self.processor(
            text=[text], images=image_inputs,
            padding="max_length", max_length=self.max_length,
            truncation=True, return_tensors="pt",
        )
        result = {}
        for k, v in inputs.items():
            if k == "image_grid_thw":
                result[k] = v
            else:
                result[k] = v.squeeze(0)

        labels = result["input_ids"].clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        result["labels"] = labels
        return result


class VLMDataCollator:
    """Collator for VLM batches with variable-size pixel_values."""

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        batch = {}
        max_len = max(f["input_ids"].shape[0] for f in features)

        for key in ("input_ids", "attention_mask", "labels", "mm_token_type_ids"):
            if key not in features[0]:
                continue
            pad_val = -100 if key == "labels" else (
                self.pad_token_id if key == "input_ids" else 0
            )
            tensors = []
            for f in features:
                t = f[key]
                pad_len = max_len - t.shape[0]
                if pad_len > 0:
                    t = torch.nn.functional.pad(t, (0, pad_len), value=pad_val)
                tensors.append(t)
            batch[key] = torch.stack(tensors)

        batch["pixel_values"] = torch.cat([f["pixel_values"] for f in features], dim=0)
        batch["image_grid_thw"] = torch.cat(
            [f["image_grid_thw"] for f in features], dim=0
        )
        return batch


def train(config: dict) -> None:
    """QLoRA fine-tune Qwen2.5-VL for severity classification."""
    project_root = Path(__file__).resolve().parent.parent.parent
    dataset_path = project_root / config["dataset_path"]
    output_adapter = project_root / config["output_adapter"]
    output_metrics = project_root / config["output_metrics"]

    logger.info("Loading dataset from %s", dataset_path)
    ds = load_from_disk(str(dataset_path))

    dataset_format = config.get("dataset_format", "single")
    label_column = config.get("label_column", "severity")
    task_name = config.get("task_name", "config_a_text_baseline")

    # Load model in 4-bit
    logger.info("Loading %s in 4-bit NF4", config["model_name"])
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        config["model_name"],
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(config["model_name"])

    # Configure image resolution for modes that use images
    if dataset_format in ("image_only", "multimodal"):
        image_cfg = config.get("image", {})
        processor.image_processor.min_pixels = image_cfg.get("min_pixels", 256 * 28 * 28)
        processor.image_processor.max_pixels = image_cfg.get("max_pixels", 768 * 28 * 28)
        logger.info(
            "Image mode: min_pixels=%d, max_pixels=%d",
            processor.image_processor.min_pixels,
            processor.image_processor.max_pixels,
        )

    # Ensure pad token
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model.config.pad_token_id = processor.tokenizer.eos_token_id

    logger.info("Model loaded. VRAM: %.1f GB", torch.cuda.memory_allocated() / 1e9)

    # Apply LoRA
    lora_cfg = config["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["rank"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # Format dataset
    train_cfg = config["training"]
    max_length = train_cfg["max_length"]
    collator = None

    if dataset_format in ("image_only", "multimodal"):
        injected_dir = project_root / config["injected_dir"]
        ds_cls = MultimodalSFTDataset if dataset_format == "multimodal" else ImageOnlySFTDataset
        logger.info("Building %s datasets (injected_dir=%s)", dataset_format, injected_dir)
        train_ds = ds_cls(
            ds["train"], injected_dir, processor, max_length, label_column,
        )
        eval_ds = ds_cls(
            ds["test"], injected_dir, processor, max_length, label_column,
        )
        collator = VLMDataCollator(pad_token_id=processor.tokenizer.pad_token_id)
    else:
        def tokenize_fn(examples):
            texts = []
            n = len(examples[label_column])
            for i in range(n):
                row = {k: examples[k][i] for k in examples}
                formatted = format_sample(row, row[label_column], processor, dataset_format)
                texts.append(formatted["text"])

            encodings = processor.tokenizer(
                texts, truncation=True, padding="max_length",
                max_length=max_length, return_tensors="pt",
            )
            encodings["labels"] = encodings["input_ids"].clone()
            encodings["labels"][encodings["labels"] == processor.tokenizer.pad_token_id] = -100
            return encodings

        logger.info("Tokenizing datasets...")
        train_ds = ds["train"].map(tokenize_fn, batched=True, batch_size=64,
                                    remove_columns=ds["train"].column_names)
        eval_ds = ds["test"].map(tokenize_fn, batched=True, batch_size=64,
                                  remove_columns=ds["test"].column_names)
        train_ds.set_format("torch")
        eval_ds.set_format("torch")

    # Training args
    output_dir = str(output_adapter) + "_checkpoints"
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg["epochs"],
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler"],
        bf16=train_cfg["bf16"],
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
    )

    # Resume from checkpoint if available
    last_ckpt = None
    ckpt_dir = Path(output_dir)
    if ckpt_dir.exists():
        ckpts = sorted(ckpt_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if ckpts:
            last_ckpt = str(ckpts[-1])
            logger.info("Resuming from %s", last_ckpt)

    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=last_ckpt)

    # Save adapter
    logger.info("Saving adapter to %s", output_adapter)
    output_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_adapter))
    processor.save_pretrained(str(output_adapter))

    # Evaluate with generation
    logger.info("Evaluating with generation on test set...")
    model.eval()
    predictions = []
    ground_truth_multi = []
    ground_truth_binary = []

    test_data = load_from_disk(str(dataset_path))["test"]
    has_binary_col = "severity_binary" in test_data.column_names
    injected_dir_eval = project_root / config["injected_dir"] if dataset_format in ("image_only", "multimodal") else None

    for i in range(len(test_data)):
        row = test_data[i]
        gt_severity = row[label_column]
        gt_binary = row["severity_binary"] if has_binary_col else to_binary(gt_severity)

        prompt = build_prompt(row, dataset_format)

        if dataset_format in ("image_only", "multimodal"):
            image_path = injected_dir_eval / f"{row['rico_id']}__{row['bug_type']}" / "buggy.png"
            image = Image.open(image_path).convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ]}]
            text_input = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            image_inputs, _ = process_vision_info(messages)
            inputs = processor(
                text=[text_input], images=image_inputs,
                return_tensors="pt", padding=True,
            ).to(model.device)
        else:
            messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
            text_input = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            inputs = processor.tokenizer(
                text_input, return_tensors="pt", truncation=True, max_length=max_length,
            ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=10, do_sample=False,
            )
        generated = output_ids[:, inputs["input_ids"].shape[1]:]
        response = processor.tokenizer.decode(generated[0], skip_special_tokens=True)

        pred = parse_severity(response)
        predictions.append(pred)
        ground_truth_multi.append(gt_severity)
        ground_truth_binary.append(gt_binary)

        if (i + 1) % 100 == 0 or (i + 1) == len(test_data):
            logger.info("Eval progress: %d/%d", i + 1, len(test_data))

    # Metrics
    pred_binary = [to_binary(p) for p in predictions]
    valid = [(pb, gb) for pb, gb in zip(pred_binary, ground_truth_binary) if pb != -1]
    valid_pred = [v[0] for v in valid]
    valid_gt = [v[1] for v in valid]

    unknown_count = sum(1 for p in predictions if p == "unknown")

    metrics = {
        "task": task_name,
        "model": config["model_name"],
        "lora_rank": lora_cfg["rank"],
        "epochs": train_cfg["epochs"],
        "test_size": len(test_data),
        "unknown_predictions": unknown_count,
        "prediction_distribution": dict(Counter(predictions)),
        "binary": {
            "valid_samples": len(valid_pred),
            "accuracy": accuracy_score(valid_gt, valid_pred),
            "precision": precision_score(valid_gt, valid_pred, zero_division=0),
            "recall": recall_score(valid_gt, valid_pred, zero_division=0),
            "f1": f1_score(valid_gt, valid_pred, zero_division=0),
            "mcc": matthews_corrcoef(valid_gt, valid_pred),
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

    save_metrics(metrics, output_metrics)
    logger.info("Results saved to %s", output_metrics)
    logger.info(
        "Binary — Acc: %.3f, F1: %.3f, MCC: %.3f (unknown: %d/%d)",
        metrics["binary"]["accuracy"],
        metrics["binary"]["f1"],
        metrics["binary"]["mcc"],
        unknown_count,
        len(test_data),
    )

    del model, processor, trainer
    cleanup_gpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
