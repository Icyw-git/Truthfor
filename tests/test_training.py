from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import yaml
from PIL import Image

from truthfor.training.augment import BenignAugmentConfig, apply_benign_augmentation
from truthfor.training.dataset import IMAGENET_MEAN, RetouchDataset, letterbox_image
from truthfor.training.export import export_onnx
from truthfor.training.losses import multitask_retouch_loss
from truthfor.training.manifest import (
    make_weighted_sampler,
    presence_target,
    resolve_record_path,
    stratified_indices,
    validate_manifest,
)
from truthfor.training.metrics import evaluate_predictions
from truthfor.training.model import LightweightRetouchNet, ModelConfig
from truthfor.training.preflight import create_pilot_config, inspect_dataset
from truthfor.training.tracking import MetricTracker, _public_config
from truthfor.training.train import train


def _record(path: Path, sample_id: str, split: str, labels: list[int | None]) -> dict:
    return {
        "sample_id": sample_id,
        "path": str(path),
        "group_id": sample_id,
        "split": split,
        "labels": labels,
    }


def _write_dataset(root: Path) -> list[dict]:
    rng = np.random.default_rng(42)
    records = []
    for split, count, width, height in (("train", 8, 61, 43), ("validation", 4, 37, 55)):
        for index in range(count):
            path = root / f"{split}_{index}.png"
            rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            labels = [0, 0, 0, 0] if index % 2 == 0 else [1, 0, 2, 0]
            records.append(_record(path, f"{split}_{index}", split, labels))
    return records


def _config(root: Path, records: list[dict], epochs: int = 1) -> Path:
    manifest = root / "synthetic_smoke.jsonl"
    manifest.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    config = yaml.safe_load(Path("configs/detector_v1.yaml").read_text(encoding="utf-8"))
    config.update(
        image_size=64,
        batch_size=3,
        gradient_accumulation=2,
        workers=0,
        epochs=epochs,
        warmup_epochs=0,
        pretrained=False,
        patience=10,
        amp=False,
        output=str(root / "run"),
        augmentation={"benign_probability": 0.0},
    )
    config["dataset"]["manifest"] = str(manifest)
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def test_multilabel_unknown_values_are_masked() -> None:
    predictions = {
        "grades": torch.zeros(2, 4, 4, requires_grad=True),
        "presence": torch.zeros(2, requires_grad=True),
    }
    known_only = torch.full((2, 4), -1, dtype=torch.int64)
    known_only[:, 2] = torch.tensor([0, 2])
    loss, _ = multitask_retouch_loss(predictions, known_only)
    loss.backward()
    assert torch.count_nonzero(predictions["grades"].grad[:, [0, 1, 3]]) == 0
    assert predictions["presence"].grad is None

    multi_label = torch.tensor([[2, 1, 3, 1], [0, 0, 0, 0]])
    multi_loss, metrics = multitask_retouch_loss(predictions, multi_label)
    assert torch.isfinite(multi_loss)
    assert metrics["presence_loss"] > 0


def test_explicit_presence_does_not_invent_operation_labels() -> None:
    record = {"labels": [None] * 4, "presence": 1}
    assert presence_target(record) == 1
    assert presence_target({"labels": [None] * 4}) == -1
    with pytest.raises(ValueError, match="conflicts"):
        presence_target({"labels": [0, 0, 0, 0], "presence": 1})

    predictions = {
        "grades": torch.zeros(2, 4, 4, requires_grad=True),
        "presence": torch.zeros(2, requires_grad=True),
    }
    loss, _ = multitask_retouch_loss(
        predictions, torch.full((2, 4), -1), torch.tensor([0, 1])
    )
    loss.backward()
    assert torch.count_nonzero(predictions["grades"].grad) == 0
    assert predictions["presence"].grad is not None
    metrics = evaluate_predictions(
        np.zeros((2, 4, 4)), np.array([-1.0, 1.0]), np.full((2, 4), -1), np.array([0, 1])
    )
    assert metrics["presence_average_precision"] == 1.0
    assert metrics["binary_average_precision"] is None


def test_letterbox_preserves_aspect_ratio_and_normalized_padding() -> None:
    rgb = np.full((40, 80, 3), 200, dtype=np.uint8)
    result = letterbox_image(rgb, 64)
    assert result.shape == (64, 64, 3)
    assert np.all(result[:16] == np.rint(IMAGENET_MEAN * 255).astype(np.uint8))
    assert np.all(result[16:48] == 200)

    record = {"sample_id": "wide", "labels": [0, 0, 0, 0], "path": "unused"}
    dataset = RetouchDataset([record], image_size=64)
    with pytest.MonkeyPatch.context() as patch:
        from types import SimpleNamespace

        patch.setattr("truthfor.training.dataset.read_image", lambda _: SimpleNamespace(rgb=rgb))
        image = dataset[0]["image"]
    assert image.shape == (3, 64, 64)
    assert torch.allclose(image[:, 0], torch.zeros(3, 64), atol=0.03)


def test_group_leakage_and_external_test_guard(tmp_path: Path) -> None:
    clean = _record(tmp_path / "a.png", "a", "train", [0, 0, 0, 0])
    modified = _record(tmp_path / "b.png", "b", "validation", [1, 0, 0, 0])
    modified["group_id"] = clean["group_id"]
    with pytest.raises(ValueError, match="group leakage"):
        validate_manifest([clean, modified])


def test_stratification_never_treats_unknown_as_clean() -> None:
    labels = np.array(
        [
            [0, 0, 0, 0],
            [-1, 0, -1, -1],
            [1, 1, 0, 0],
            [-1, 1, -1, -1],
            [0, 2, 0, 0],
        ]
    )
    clean = stratified_indices(labels, {"clean": 1}, seed=42)
    assert clean.tolist() == [0]
    multi = stratified_indices(labels, {"multi": 1}, seed=42)
    assert multi.tolist() == [2]
    face_lift = stratified_indices(labels, {"face_lift": 2}, seed=42)
    assert set(face_lift.tolist()) == {2, 4}
    with pytest.raises(ValueError, match="no samples"):
        stratified_indices(labels[:1], {"multi": 1}, seed=42)
    with pytest.raises(ValueError, match="pad|count|replace"):
        stratified_indices(labels, {"face_lift": 4}, seed=42)


def test_augmentation_is_epoch_deterministic_and_configured() -> None:
    rgb = np.random.default_rng(2).integers(0, 256, (37, 61, 3), dtype=np.uint8)
    config = BenignAugmentConfig.from_mapping(
        {
            "benign_probability": 1.0,
            "tone_probability": 0.0,
            "denoise_probability": 0.0,
            "sharpen_probability": 0.0,
            "blur_probability": 0.0,
            "resize_probability": 0.0,
            "jpeg_probability": 1.0,
            "webp_probability": 0.0,
            "jpeg_quality": [65, 65],
        }
    )
    first, operations = apply_benign_augmentation(rgb, np.random.default_rng([42, 1, 0]), config)
    second, _ = apply_benign_augmentation(rgb, np.random.default_rng([42, 1, 0]), config)
    assert operations == ["jpeg"]
    assert np.array_equal(first, second)
    assert first.shape == rgb.shape
    with pytest.raises(ValueError, match="unknown augmentation"):
        BenignAugmentConfig.from_mapping({"horizontal_flip": True})


def test_model_loss_and_dynamic_spatial_forward() -> None:
    torch.manual_seed(0)
    model = LightweightRetouchNet(ModelConfig(pretrained=False)).eval()
    with torch.no_grad():
        outputs = model(torch.randn(2, 3, 64, 96))
    assert outputs["grades"].shape == (2, 4, 4)
    assert outputs["presence"].shape == (2,)


def test_cpu_training_resume_and_dynamic_onnx_export(tmp_path: Path) -> None:
    records = _write_dataset(tmp_path)
    config_path = _config(tmp_path, records)
    best = train(config_path, device_override="cpu")
    history = json.loads((tmp_path / "run" / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 1
    assert history[0]["validation"]["samples"] == 4
    assert history[0]["validation"]["binary_average_precision"] is not None
    assert best.exists() and (tmp_path / "run" / "last.pt").exists()

    resumed_config = copy.deepcopy(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    resumed_config["epochs"] = 2
    resumed_path = tmp_path / "resumed.yaml"
    resumed_path.write_text(yaml.safe_dump(resumed_config, sort_keys=False), encoding="utf-8")
    train(resumed_path, device_override="cpu", resume=tmp_path / "run" / "last.pt")
    resumed_history = json.loads((tmp_path / "run" / "history.json").read_text(encoding="utf-8"))
    assert [entry["epoch"] for entry in resumed_history] == [0, 1]

    onnx_path = export_onnx(best, tmp_path / "detector.onnx", image_size=64)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    grades, presence = session.run(None, {"image": np.zeros((1, 3, 80, 64), dtype=np.float32)})
    assert grades.shape == (1, 4, 4)
    assert presence.shape == (1,)


def test_external_test_is_rejected_for_training(tmp_path: Path) -> None:
    records = _write_dataset(tmp_path)
    records[0]["role"] = "external_test"
    path = _config(tmp_path, records)
    with pytest.raises(ValueError, match="external test"):
        train(path, smoke=True, device_override="cpu")


def test_weighted_sampler_and_relative_gpu_host_paths(tmp_path: Path) -> None:
    records = _write_dataset(tmp_path)
    for record in records:
        record["path"] = str(Path(record["path"]).relative_to(tmp_path))
        record["sample_weight"] = 1.0
    assert resolve_record_path(records[0], "manifests/train.jsonl", tmp_path) == tmp_path / "train_0.png"
    sampler = make_weighted_sampler(records, seed=42, epoch=3)
    assert sampler is not None
    assert len(list(iter(sampler))) == len(records)
    broken = [dict(record) for record in records]
    del broken[0]["sample_weight"]
    with pytest.raises(ValueError, match="all records"):
        make_weighted_sampler(broken, seed=42, epoch=0)


def test_preflight_dataset_and_pilot_config(tmp_path: Path) -> None:
    records = _write_dataset(tmp_path)
    base = _config(tmp_path, records)
    config = yaml.safe_load(base.read_text(encoding="utf-8"))
    config["dataset"]["root"] = str(tmp_path)
    for record in records:
        record["path"] = Path(record["path"]).name
    manifest = Path(config["dataset"]["manifest"])
    manifest.write_text("\n".join(json.dumps(record) for record in records) + "\n", encoding="utf-8")
    base.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = inspect_dataset(records, manifest, tmp_path, image_checks=4)
    assert report["split_images"] == {"train": 8, "validation": 4}
    assert report["split_groups"] == {"train": 8, "validation": 4}
    assert report["image_checks"] == 4

    pilot_path = tmp_path / "pilot.yaml"
    pilot = create_pilot_config(base, pilot_path, max_train_samples=2000)
    assert pilot["epochs"] == 2
    assert pilot["device"] == "cuda"
    assert pilot["warmup_epochs"] == 0
    assert pilot["dataset"]["max_train_samples"] == 2000
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        create_pilot_config(base, pilot_path)


def test_preflight_rejects_missing_image(tmp_path: Path) -> None:
    records = _write_dataset(tmp_path)
    records[0]["path"] = str(tmp_path / "missing.png")
    with pytest.raises(ValueError, match="missing image files"):
        inspect_dataset(records, tmp_path / "manifest.jsonl", None)


def test_tracker_disabled_does_not_import_swanlab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "swanlab", None)
    tracker = MetricTracker({"tracking": {"mode": "disabled"}}, tmp_path, "cpu")
    assert tracker.run is None
    tracker.finish()


def test_tracker_online_requires_environment_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SWANLAB_API_KEY", raising=False)
    with pytest.raises(ValueError, match="SWANLAB_API_KEY"):
        MetricTracker({"tracking": {"mode": "online"}}, tmp_path, "cpu")


def test_tracker_public_config_excludes_paths_and_secrets() -> None:
    config = {
        "learning_rate": 0.0003,
        "tracking": {"mode": "online"},
        "dataset": {"root": "/private/faces", "manifest": "/private/manifest.jsonl"},
        "api_key": "not-for-upload",
        "_train_images": 2,
        "_validation_images": 2,
        "_model_parameters": 10,
    }
    public = _public_config(config)
    assert "dataset" not in public
    assert "api_key" not in public
    assert public["learning_rate"] == 0.0003
