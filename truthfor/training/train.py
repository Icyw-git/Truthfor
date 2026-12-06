from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .augment import BenignAugmentConfig
from .dataset import RetouchDataset, collate_retouch_batch
from .distill import DistillationConfig, distillation_loss
from .fal import load_teacher
from .losses import multitask_retouch_loss
from .manifest import load_manifest, make_weighted_sampler, presence_target
from .metrics import evaluate_predictions
from .model import build_detector, count_parameters
from .tracking import MetricTracker


def load_config(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise TypeError("training config must be a mapping")
    return config


def _loss(
    predictions: dict[str, torch.Tensor],
    labels: torch.Tensor,
    config: dict,
    presence_labels: torch.Tensor | None = None,
):
    return multitask_retouch_loss(
        predictions,
        labels,
        presence_labels,
        gamma=float(config["loss"]["type_focal_gamma"]),
        type_weight=float(config["loss"]["type_weight"]),
        binary_weight=float(config["loss"]["binary_weight"]),
        grade_weight=float(config["loss"]["grade_weight"]),
        grade_tolerance=float(config["loss"]["grade_tolerance"]),
    )


def _label_coverage(records: list[dict]) -> list[float]:
    counts = [0, 0, 0, 0]
    for record in records:
        for task, value in enumerate(record["labels"]):
            counts[task] += int(value is not None)
    total = max(1, len(records))
    return [count / total for count in counts]


def _presence_coverage(records: list[dict]) -> float:
    known = sum(int(presence_target(record) >= 0) for record in records)
    return known / max(1, len(records))


def _criterion(
    predictions: dict[str, torch.Tensor],
    labels: torch.Tensor,
    presence_labels: torch.Tensor,
    config: dict,
    teacher_predictions: dict[str, torch.Tensor] | None = None,
    distillation: DistillationConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    loss, metrics = _loss(predictions, labels, config, presence_labels)
    if teacher_predictions is None or distillation is None:
        return loss, metrics
    kd_loss, kd_metrics = distillation_loss(
        predictions, teacher_predictions, labels, presence_labels, distillation
    )
    total = (1.0 - distillation.alpha) * loss + distillation.alpha * kd_loss
    metrics = {
        **metrics,
        **kd_metrics,
        "hard_loss": metrics["loss"],
        "loss": float(total.detach()),
    }
    return total, metrics


def _mean_metrics(items: list[dict[str, float]]) -> dict[str, float]:
    if not items:
        raise ValueError("cannot average an empty metric list")
    return {key: float(np.mean([item[key] for item in items])) for key in items[0]}


@torch.no_grad()
def validate(model: torch.nn.Module, loader: DataLoader, device: torch.device, config: dict) -> dict:
    model.eval()
    losses = []
    grade_logits = []
    presence_logits = []
    labels = []
    presence_labels = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["labels"].to(device, non_blocking=True)
        predictions = model(images)
        _, metrics = _loss(predictions, targets, config, batch["presence"].to(device, non_blocking=True))
        losses.append(metrics)
        grade_logits.append(predictions["grades"].float().cpu().numpy())
        presence_logits.append(predictions["presence"].float().cpu().numpy())
        labels.append(targets.cpu().numpy())
        presence_labels.append(batch["presence"].numpy())
    result = evaluate_predictions(
        np.concatenate(grade_logits),
        np.concatenate(presence_logits),
        np.concatenate(labels),
        np.concatenate(presence_labels),
    )
    result["loss"] = _mean_metrics(losses)["loss"]
    return result


def _checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    config: dict,
    epoch: int,
    best_score: float,
    epochs_without_improvement: int,
) -> dict:
    unwrapped = getattr(model, "_orig_mod", model)
    return {
        "format_version": 1,
        "model": unwrapped.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config,
        "epoch": epoch,
        "best_score": best_score,
        "epochs_without_improvement": epochs_without_improvement,
        "parameters": count_parameters(unwrapped),
        "label_coverage": config.get("_label_coverage"),
        "presence_coverage": config.get("_presence_coverage"),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def _save_checkpoint(state: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(
    config_path: str | Path,
    smoke: bool = False,
    device_override: str | None = None,
    resume: str | Path | None = None,
) -> Path:
    config = load_config(config_path)
    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    requested_device = device_override or str(config.get("device", "auto"))
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    records = load_manifest(config["dataset"]["manifest"])
    train_records = [record for record in records if record["split"] == "train"]
    validation_records = [record for record in records if record["split"] == "validation"]
    if any(record.get("role") == "external_test" for record in train_records + validation_records):
        raise ValueError("external test records cannot be used for training or validation")
    limit = int(config["dataset"].get("max_train_samples", 0))
    if limit > 0:
        train_records = train_records[:limit]
    if smoke:
        train_records = train_records[: min(8, len(train_records))]
        validation_records = validation_records[: min(4, len(validation_records))]
    if smoke:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    if not train_records or not validation_records:
        raise ValueError("both train and validation records are required")
    augmentation = BenignAugmentConfig.from_mapping(config.get("augmentation"))
    manifest_path = config["dataset"]["manifest"]
    data_root = config["dataset"].get("root")
    dataset_options = {"manifest_path": manifest_path, "data_root": data_root}
    train_set = RetouchDataset(train_records, config["image_size"], train=True, seed=seed, augmentation=augmentation, **dataset_options)
    validation_set = RetouchDataset(validation_records, config["image_size"], train=False, **dataset_options)
    batch_size = 2 if smoke else int(config["batch_size"])
    workers = 0 if smoke else int(config["workers"])
    validation_loader = DataLoader(validation_set, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=collate_retouch_batch, pin_memory=device.type == "cuda")
    model = build_detector(config, smoke=smoke)
    model.to(device)
    teacher = None
    distillation = None
    distill_options = dict(config.get("distillation") or {})
    if distill_options.get("enabled"):
        teacher, coverage, presence_coverage = load_teacher(
            distill_options["teacher_checkpoint"],
            fal_repo=distill_options.get("fal_repo", "third_party/FALdetector"),
            image_size=int(config["image_size"]),
            dropout=float(config["dropout"]),
        )
        teacher.to(device)
        distillation = DistillationConfig.from_mapping(
            distill_options,
            teacher_coverage=coverage,
            presence_coverage=presence_coverage,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    epochs = 1 if smoke else int(config["epochs"])
    warmup_epochs = min(int(config["warmup_epochs"]), max(0, epochs - 1))
    minimum_ratio = float(config["min_learning_rate"]) / float(config["learning_rate"])
    if not 0 <= minimum_ratio <= 1:
        raise ValueError("min_learning_rate must be between zero and learning_rate")

    def learning_rate_factor(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs - 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)
    amp_enabled = bool(config["amp"] and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    if bool(config.get("compile", False)):
        model = torch.compile(model)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    config["_train_images"] = len(train_records)
    config["_validation_images"] = len(validation_records)
    config["_model_parameters"] = count_parameters(getattr(model, "_orig_mod", model))
    config["_teacher_parameters"] = count_parameters(teacher) if teacher is not None else 0
    config["_label_coverage"] = _label_coverage(train_records)
    config["_presence_coverage"] = _presence_coverage(train_records)
    tracker = MetricTracker(config, output, device.type, enabled=not smoke)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    start_epoch = 0
    best_score = -math.inf
    epochs_without_improvement = 0
    history = []
    resume_path = resume or config.get("resume")
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        getattr(model, "_orig_mod", model).load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = int(state["epoch"]) + 1
        best_score = float(state["best_score"])
        epochs_without_improvement = int(state["epochs_without_improvement"])
        history_path = output / "history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        rng = state.get("rng", {})
        if "python" in rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            if rng["cuda"] is not None and device.type == "cuda":
                torch.cuda.set_rng_state_all(rng["cuda"])
        if start_epoch >= epochs:
            raise ValueError(f"checkpoint already reached epoch {start_epoch}; increase epochs before resuming")

    accumulation = int(config["gradient_accumulation"])
    if accumulation < 1:
        raise ValueError("gradient_accumulation must be at least one")
    selection_key = str(config["selection_metric"]).removeprefix("validation_")
    try:
        for epoch in range(start_epoch, epochs):
            train_set.set_epoch(epoch)
            generator = torch.Generator().manual_seed(seed + epoch)
            sampler = make_weighted_sampler(train_records, seed, epoch)
            train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=sampler is None, sampler=sampler, num_workers=workers, collate_fn=collate_retouch_batch, pin_memory=device.type == "cuda", generator=generator)
            model.train()
            started = time.perf_counter()
            train_metrics = []
            optimizer.zero_grad(set_to_none=True)
            for index, batch in enumerate(train_loader):
                images = batch["image"].to(device)
                labels = batch["labels"].to(device)
                presence = batch["presence"].to(device)
                group_start = (index // accumulation) * accumulation
                group_size = min(accumulation, len(train_loader) - group_start)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                    predictions = model(images)
                    teacher_predictions = None
                    if teacher is not None:
                        with torch.no_grad():
                            teacher_predictions = teacher(images)
                    loss, metrics = _criterion(
                        predictions,
                        labels,
                        presence,
                        config,
                        teacher_predictions,
                        distillation,
                    )
                    scaled_loss = loss / group_size
                scaler.scale(scaled_loss).backward()
                train_metrics.append(metrics)
                should_step = (index + 1) % accumulation == 0 or index + 1 == len(train_loader)
                if should_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            validation_metrics = validate(getattr(model, "_orig_mod", model), validation_loader, device, config)
            scheduler.step()
            score = validation_metrics.get(selection_key)
            if score is None or not math.isfinite(float(score)):
                raise ValueError(f"selection metric is unavailable: {selection_key}; add both classes to validation")
            improved = float(score) > best_score
            best_score = max(best_score, float(score))
            epochs_without_improvement = 0 if improved else epochs_without_improvement + 1
            epoch_record = {"epoch": epoch, "train": _mean_metrics(train_metrics), "validation": validation_metrics, "learning_rate": float(optimizer.param_groups[0]["lr"]), "seconds": time.perf_counter() - started, "device": str(device), "train_images": len(train_records)}
            history.append(epoch_record)
            (output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            tracker.log_epoch(epoch_record, device.type)
            state = _checkpoint(model, optimizer, scheduler, scaler, config, epoch, best_score, epochs_without_improvement)
            _save_checkpoint(state, output / "last.pt")
            if improved:
                _save_checkpoint(state, output / "best.pt")
            print(json.dumps(epoch_record, ensure_ascii=False), flush=True)
            if epochs_without_improvement > int(config["patience"]):
                break
    finally:
        tracker.finish()
    (output / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return output / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/detector_v1.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--resume")
    parser.add_argument("--tracking", choices=("disabled", "online", "offline", "local"))
    args = parser.parse_args()
    if args.tracking:
        config = load_config(args.config)
        config.setdefault("tracking", {})["mode"] = args.tracking
        output = Path(config["output"])
        output.mkdir(parents=True, exist_ok=True)
        tracking_config = output / "resolved_config.yaml"
        tracking_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        args.config = str(tracking_config)
    checkpoint = train(args.config, smoke=args.smoke, device_override=args.device, resume=args.resume)
    print(checkpoint)


if __name__ == "__main__":
    main()

