"""Download and preprocess Eclipse/Mozilla bug reports for severity classification."""

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import train_test_split

from src.utils import load_config, setup_logging

logger = setup_logging("download_eclipse")


def download_and_preprocess(config: dict) -> DatasetDict:
    """Download dataset and apply severity filtering + binary grouping."""
    logger.info("Downloading dataset: %s", config["dataset_name"])
    raw = load_dataset(config["dataset_name"], split="train")
    logger.info("Raw dataset size: %d", len(raw))

    severe_set = set(config["severe_labels"])
    non_severe_set = set(config["non_severe_labels"])
    exclude_set = set(config["exclude_labels"])

    records = []
    for row in raw:
        severity = row["Severity Label"].strip().lower()
        if severity in exclude_set:
            continue

        if severity in severe_set:
            severity_binary = 1
        elif severity in non_severe_set:
            severity_binary = 0
        else:
            continue

        records.append({
            "bug_id": str(row["Bug ID"]),
            "summary": row["Short Description"],
            "severity": severity,
            "severity_binary": severity_binary,
            "project": row["Project"],
            "resolution": row["Resolution Status"],
        })

    logger.info("After filtering: %d samples (excluded %d with label in %s)",
                len(records), len(raw) - len(records), exclude_set)

    labels = [r["severity_binary"] for r in records]
    train_records, test_records = train_test_split(
        records,
        test_size=config["test_size"],
        random_state=config["random_seed"],
        stratify=labels,
    )

    train_ds = Dataset.from_list(train_records)
    test_ds = Dataset.from_list(test_records)
    ds = DatasetDict({"train": train_ds, "test": test_ds})

    logger.info("Train: %d, Test: %d", len(train_ds), len(test_ds))
    return ds


def compute_stats(ds: DatasetDict) -> dict:
    """Compute dataset statistics for validation."""
    stats = {}
    for split_name, split_ds in ds.items():
        sev_counts = Counter(split_ds["severity"])
        binary_counts = Counter(split_ds["severity_binary"])
        proj_counts = Counter(split_ds["project"])
        text_lengths = [len(s) for s in split_ds["summary"]]

        stats[split_name] = {
            "total": len(split_ds),
            "severity_distribution": dict(sorted(sev_counts.items())),
            "binary_distribution": {
                "severe": binary_counts.get(1, 0),
                "non_severe": binary_counts.get(0, 0),
            },
            "project_distribution": dict(sorted(proj_counts.items(), key=lambda x: -x[1])),
            "text_length": {
                "mean": sum(text_lengths) / len(text_lengths),
                "min": min(text_lengths),
                "max": max(text_lengths),
            },
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    project_root = Path(__file__).resolve().parent.parent.parent

    output_dir = project_root / config["output_dir"]
    stats_dir = project_root / config["stats_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    ds = download_and_preprocess(config)
    stats = compute_stats(ds)

    ds.save_to_disk(str(output_dir))
    logger.info("Dataset saved to %s", output_dir)

    stats_path = stats_dir / "eclipse_mozilla_stats.json"
    with stats_path.open("w") as f:
        json.dump(stats, f, indent=2)
    logger.info("Stats saved to %s", stats_path)

    for split_name, split_stats in stats.items():
        logger.info(
            "%s — total: %d, severe: %d, non-severe: %d",
            split_name,
            split_stats["total"],
            split_stats["binary_distribution"]["severe"],
            split_stats["binary_distribution"]["non_severe"],
        )


if __name__ == "__main__":
    main()
