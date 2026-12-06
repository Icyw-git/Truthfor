from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import torch
import yaml
from PIL import Image

from .manifest import TASK_NAMES, load_manifest, presence_target, resolve_record_path
from .train import load_config


def _check_pilot_coverage(records: list[dict], max_train_samples: int) -> None:
    for split, limit in (("train", max_train_samples), ("validation", None)):
        selected = [record for record in records if record["split"] == split][:limit]
        explicit_presence = any(record.get("presence") is not None for record in selected)
        if explicit_presence:
            if len({presence_target(record) for record in selected}) < 2:
                raise ValueError(f"pilot {split} subset lacks both presence classes")
            continue
        for task_index, task in enumerate(TASK_NAMES):
            known = [record["labels"][task_index] for record in selected if record["labels"][task_index] is not None]
            if len({value > 0 for value in known}) < 2:
                raise ValueError(
                    f"pilot {split} subset lacks both negative and positive labels for {task}; "
                    "use a stratified manifest or adjust the pilot subset before training"
                )


def inspect_dataset(
    records: list[dict],
    manifest_path: str | Path,
    data_root: str | Path | None,
    image_checks: int = 16,
) -> dict:
    missing_paths = []
    checked_paths: set[Path] = set()
    for record in records:
        path = resolve_record_path(record, manifest_path, data_root)
        if not path.is_file():
            missing_paths.append(str(path))
            if len(missing_paths) >= 10:
                break
    if missing_paths:
        raise ValueError("missing image files (up to 10 shown): " + ", ".join(missing_paths))

    split_groups: dict[str, set[str]] = defaultdict(set)
    split_counts: dict[str, int] = defaultdict(int)
    task_positive: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    grade_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    weighted = {"train": 0, "validation": 0}
    image_errors = []
    dimensions = []
    for index, record in enumerate(records):
        split = record["split"]
        split_counts[split] += 1
        split_groups[split].add(record["group_id"])
        target = presence_target(record)
        if target >= 0:
            task_positive[split]["presence"] += target
        for task, value in zip(TASK_NAMES, record["labels"], strict=True):
            if value is not None:
                grade_counts[split][f"{task}_grade_{value}"] += 1
                task_positive[split][task] += int(value > 0)
        if split in weighted:
            weighted[split] += int("sample_weight" in record)
        if index < image_checks:
            path = resolve_record_path(record, manifest_path, data_root).resolve()
            if path in checked_paths:
                continue
            checked_paths.add(path)
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dimensions.append(list(image.size))
            except (OSError, SyntaxError, ValueError) as error:
                image_errors.append(f"{path}: {error}")
                if len(image_errors) >= 10:
                    break
    if image_errors:
        raise ValueError("invalid images (up to 10 shown): " + "; ".join(image_errors))
    if len(records) > 2 and (split_counts["train"] < 2 or split_counts["validation"] < 2):
        raise ValueError("need at least two train and two validation images")

    return {
        "manifest": str(manifest_path),
        "data_root": str(data_root or ""),
        "images": len(records),
        "split_images": dict(split_counts),
        "split_groups": {key: len(value) for key, value in split_groups.items()},
        "positive_labels": {key: dict(value) for key, value in task_positive.items()},
        "grade_counts": {key: dict(value) for key, value in grade_counts.items()},
        "weighted_samples": weighted,
        "image_checks": len(dimensions),
        "min_width": min((size[0] for size in dimensions), default=None),
        "min_height": min((size[1] for size in dimensions), default=None),
        "max_width": max((size[0] for size in dimensions), default=None),
        "max_height": max((size[1] for size in dimensions), default=None),
        "external_test_in_training": any(
            record["split"] in ("train", "validation") and record.get("role") == "external_test"
            for record in records
        ),
    }


def create_pilot_config(base_config_path: str | Path, output_path: str | Path, max_train_samples: int = 2000) -> dict:
    if max_train_samples < 2:
        raise ValueError("pilot max_train_samples must be at least two")
    config = load_config(base_config_path)
    pilot_output = "runs/detector_pilot"
    if str(config.get("output", "")).startswith("runs/"):
        pilot_output = config["output"].removesuffix("/") + "_pilot"
    config.update(
        device="cuda",
        epochs=2,
        warmup_epochs=0,
        patience=2,
        resume="",
        output=pilot_output,
    )
    config["dataset"]["max_train_samples"] = max_train_samples
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing pilot config: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return config


def environment_report(device: str) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch cannot use CUDA. Check nvidia-smi and install a CUDA-enabled torch/torchvision pair. "
            "A CPU-only torch wheel will never enable GPU training."
        )
    if device == "cpu":
        raise ValueError("preflight requires --device cuda for GPU training; use train --smoke for CPU-only debugging")
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": __import__("torchvision").__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        "disk_free_gib": round(shutil.disk_usage(Path.cwd()).free / 2**30, 1),
    }
    return report


def preflight(config_path: str | Path, output_path: str | Path, max_train_samples: int = 2000) -> dict:
    config = load_config(config_path)
    pilot_path = Path(output_path)
    if pilot_path.exists():
        raise FileExistsError(f"refusing to overwrite existing pilot config: {pilot_path}")
    manifest_path = Path(config["dataset"]["manifest"])
    records = load_manifest(manifest_path)
    dataset = inspect_dataset(records, manifest_path, config["dataset"].get("root"))
    if dataset["external_test_in_training"]:
        raise ValueError("external test data is present in train or validation")
    _check_pilot_coverage(records, max_train_samples)
    environment = environment_report("cuda")
    pilot = create_pilot_config(config_path, pilot_path, max_train_samples)
    pilot_path.write_text(
        yaml.safe_dump(
            {
                **pilot,
                "dataset": {**pilot["dataset"], "manifest": str(manifest_path)},
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    result = {
        "status": "ready",
        "environment": environment,
        "dataset": dataset,
        "pilot_config": str(pilot_path),
        "command": f".venv/bin/python -m truthfor.training.train --config {pilot_path} --device cuda",
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Check GPU-host data and generate a two-epoch pilot config")
    parser.add_argument("--config", default="configs/detector_v1.yaml")
    parser.add_argument("--output", default="configs/detector_v1_pilot.yaml")
    parser.add_argument("--max-train-samples", type=int, default=2000)
    args = parser.parse_args()
    preflight(args.config, args.output, args.max_train_samples)


if __name__ == "__main__":
    main()
