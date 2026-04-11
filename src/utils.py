"""Shared utilities for VisionTriage."""

import gc
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    path = Path(path)
    with path.open() as f:
        config = yaml.safe_load(f)

    if "base_config" in config:
        base_path = Path(config.pop("base_config"))
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        base = load_config(base_path)
        _deep_merge(base, config)
        config = base

    return config


def _deep_merge(base: dict, override: dict) -> None:
    """Recursively merge override into base, modifying base in place."""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a named logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(name)s] %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def get_device() -> torch.device:
    """Return the current CUDA device, respecting CUDA_VISIBLE_DEVICES."""
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    raise RuntimeError("No CUDA device available. All phases require GPU.")


def cleanup_gpu() -> None:
    """Release GPU memory and verify it's freed."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        allocated = torch.cuda.memory_allocated()
        if allocated > 1e8:
            logging.getLogger("utils").warning(
                f"GPU memory not fully released: {allocated / 1e9:.2f} GB still allocated"
            )


def save_metrics(metrics: dict[str, Any], path: str | Path) -> None:
    """Save metrics dict as JSON with timestamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **metrics,
    }
    with path.open("w") as f:
        json.dump(output, f, indent=2, default=str)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
