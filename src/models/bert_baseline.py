"""BERT-base sanity check for binary severity classification."""

import argparse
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
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.utils import cleanup_gpu, load_config, save_metrics, setup_logging

logger = setup_logging("bert_baseline")


class SeverityDataset(Dataset):
    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_and_evaluate(config: dict) -> None:
    """Fine-tune BERT-base on binary severity and evaluate."""
    project_root = Path(__file__).resolve().parent.parent.parent
    dataset_path = project_root / config["dataset_path"]
    output_path = project_root / config["output_path"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # Load data
    ds = load_from_disk(str(dataset_path))
    train_texts = list(ds["train"]["summary"])
    train_labels = list(ds["train"]["severity_binary"])
    test_texts = list(ds["test"]["summary"])
    test_labels = list(ds["test"]["severity_binary"])

    logger.info("Train: %d, Test: %d", len(train_texts), len(test_texts))

    # Tokenize
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    train_enc = tokenizer(
        train_texts, truncation=True, padding=True,
        max_length=config["max_length"], return_tensors="pt",
    )
    test_enc = tokenizer(
        test_texts, truncation=True, padding=True,
        max_length=config["max_length"], return_tensors="pt",
    )

    train_dataset = SeverityDataset(train_enc, train_labels)
    test_dataset = SeverityDataset(test_enc, test_labels)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"])

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model_name"], num_labels=2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    total_steps = len(train_loader) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps,
    )

    # Train
    model.train()
    for epoch in range(config["epochs"]):
        total_loss = 0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        logger.info("Epoch %d/%d — loss: %.4f", epoch + 1, config["epochs"], avg_loss)

    # Evaluate
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    metrics = {
        "task": "bert_sanity_check",
        "model": config["model_name"],
        "epochs": config["epochs"],
        "train_size": len(train_texts),
        "test_size": len(test_texts),
        "binary": {
            "accuracy": accuracy_score(all_labels, all_preds),
            "precision": precision_score(all_labels, all_preds, zero_division=0),
            "recall": recall_score(all_labels, all_preds, zero_division=0),
            "f1": f1_score(all_labels, all_preds, zero_division=0),
            "mcc": matthews_corrcoef(all_labels, all_preds),
        },
        "classification_report": classification_report(
            all_labels, all_preds,
            target_names=["non_severe", "severe"],
            output_dict=True, zero_division=0,
        ),
    }

    save_metrics(metrics, output_path)
    logger.info("Results saved to %s", output_path)
    logger.info(
        "Binary — Acc: %.3f, F1: %.3f, MCC: %.3f",
        metrics["binary"]["accuracy"],
        metrics["binary"]["f1"],
        metrics["binary"]["mcc"],
    )

    del model, tokenizer
    cleanup_gpu()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    train_and_evaluate(config)


if __name__ == "__main__":
    main()
