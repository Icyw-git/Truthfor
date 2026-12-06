from __future__ import annotations

import importlib
import math
import os
from pathlib import Path


class MetricTracker:
    def __init__(self, config: dict, output: Path, device: str, enabled: bool = True) -> None:
        self.settings = dict(config.get("tracking") or {})
        self.mode = self.settings.get("mode", "disabled") if enabled else "disabled"
        if self.mode not in ("disabled", "online", "offline", "local"):
            raise ValueError("tracking.mode must be disabled, online, offline, or local")
        self.run = None
        self.swanlab = None
        if self.mode == "disabled":
            return
        if self.mode == "online" and not os.environ.get("SWANLAB_API_KEY"):
            raise ValueError("tracking online requires SWANLAB_API_KEY in the shell environment")
        self.swanlab = importlib.import_module("swanlab")
        public_config = _public_config(config)
        self.run = self.swanlab.init(
            project=self.settings.get("project", "TruthFor"),
            experiment_name=self.settings.get("experiment_name", output.name),
            config=public_config,
            mode=self.mode,
            logdir=str(output / "swanlog"),
            on_online_error="raise",
        )
        self.log(
            {
                "model/parameters": public_config["model_parameters"],
                "dataset/train_images": public_config["train_images"],
                "dataset/validation_images": public_config["validation_images"],
            },
            step=0,
        )
        if device != "cuda":
            self.log({"system/cuda_enabled": 0}, step=0)

    def log_epoch(self, record: dict, device: str) -> None:
        if self.swanlab is None:
            return
        epoch = int(record["epoch"])
        metrics = {}
        for name, value in record["train"].items():
            metrics[f"train/{name}"] = value
        for name, value in record["validation"].items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                metrics[f"validation/{name}"] = value
        metrics["epoch"] = epoch
        metrics["train/learning_rate"] = record["learning_rate"]
        metrics["train/epoch_seconds"] = record["seconds"]
        metrics["train/samples_per_second"] = record["train_images"] / record["seconds"]
        if device == "cuda":
            metrics["system/gpu_memory_allocated_gib"] = __import__("torch").cuda.max_memory_allocated() / 2**30
        self.log(metrics, step=epoch + 1)

    def log(self, metrics: dict, step: int) -> None:
        if self.swanlab is not None:
            self.swanlab.log(metrics, step=step)

    def finish(self) -> None:
        if self.swanlab is not None:
            self.swanlab.finish()


def _public_config(config: dict) -> dict:
    keys = (
        "seed",
        "device",
        "image_size",
        "batch_size",
        "gradient_accumulation",
        "workers",
        "epochs",
        "learning_rate",
        "min_learning_rate",
        "weight_decay",
        "warmup_epochs",
        "patience",
        "amp",
        "pretrained",
        "dropout",
        "loss",
        "augmentation",
        "selection_metric",
        "task",
    )
    public = {key: config[key] for key in keys if key in config}
    forbidden_fragments = ("key", "token", "secret", "password")
    if any(fragment in key.lower() for key in public for fragment in forbidden_fragments):
        raise ValueError("refusing to send potential credentials to experiment tracker")
    public.update(
        train_images=config["_train_images"],
        validation_images=config["_validation_images"],
        model_parameters=config["_model_parameters"],
    )
    return public
