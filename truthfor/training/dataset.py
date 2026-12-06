from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..imageio import read_image
from .augment import BenignAugmentConfig, apply_benign_augmentation
from .manifest import normalize_labels, presence_target, resolve_record_path

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox_image(rgb: np.ndarray, image_size: int) -> np.ndarray:
    """Resize without changing aspect ratio; padding becomes zero after normalization."""
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("expected a non-empty HxWx3 image")
    height, width = image.shape[:2]
    scale = image_size / max(height, width)
    resized_width = min(image_size, max(1, round(width * scale)))
    resized_height = min(image_size, max(1, round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=interpolation)
    canvas = np.empty((image_size, image_size, 3), dtype=np.uint8)
    canvas[:] = np.rint(IMAGENET_MEAN * 255.0).astype(np.uint8)
    left = (image_size - resized_width) // 2
    top = (image_size - resized_height) // 2
    canvas[top : top + resized_height, left : left + resized_width] = resized
    return canvas


class RetouchDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        image_size: int = 384,
        train: bool = False,
        seed: int = 42,
        augmentation: BenignAugmentConfig | None = None,
        manifest_path: str | None = None,
        data_root: str | None = None,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.train = train
        self.seed = seed
        self.augmentation = augmentation or BenignAugmentConfig()
        self.manifest_path = manifest_path
        self.data_root = data_root
        self.epoch = 0
        if not records:
            raise ValueError("dataset is empty")
        for record in records:
            normalize_labels(record["labels"])
            presence_target(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        record = self.records[index]
        path = record["path"] if self.manifest_path is None else resolve_record_path(record, self.manifest_path, self.data_root)
        bundle = read_image(path)
        image = bundle.rgb
        if self.train:
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image, _ = apply_benign_augmentation(image, rng, self.augmentation)
        image = letterbox_image(image, self.image_size)
        array = image.astype(np.float32) / 255.0
        array = (array - IMAGENET_MEAN) / IMAGENET_STD
        labels = np.full(4, -1, dtype=np.int64)
        for task, value in enumerate(normalize_labels(record["labels"])):
            if value is not None:
                labels[task] = value
        return {
            "image": torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))),
            "labels": torch.from_numpy(labels),
            "presence": torch.tensor(presence_target(record), dtype=torch.int64),
            "sample_id": record["sample_id"],
        }

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def collate_retouch_batch(items: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "image": torch.stack([item["image"] for item in items]),
        "labels": torch.stack([item["labels"] for item in items]),
        "presence": torch.stack([item["presence"] for item in items]),
        "sample_id": [item["sample_id"] for item in items],
    }

