from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BenignAugmentConfig:
    probability: float = 0.5
    jpeg_probability: float = 0.3
    webp_probability: float = 0.15
    jpeg_quality: tuple[int, int] = (65, 100)
    webp_quality: tuple[int, int] = (65, 100)
    resize_probability: float = 0.3
    resize_scale: tuple[float, float] = (0.65, 1.5)
    tone_probability: float = 0.2
    tone_strength: tuple[float, float] = (0.08, 0.28)
    denoise_probability: float = 0.12
    sharpen_probability: float = 0.08
    blur_probability: float = 0.05

    @classmethod
    def from_mapping(cls, values: dict | None) -> BenignAugmentConfig:
        values = dict(values or {})
        if "benign_probability" in values:
            values["probability"] = values.pop("benign_probability")
        for name in ("jpeg_quality", "webp_quality", "resize_scale", "tone_strength"):
            if name in values:
                values[name] = tuple(values[name])
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown augmentation settings: {sorted(unknown)}")
        config = cls(**values)
        for name in ("jpeg_quality", "webp_quality"):
            low, high = getattr(config, name)
            if not 0 <= low <= high <= 100:
                raise ValueError(f"{name} must be an ordered range in [0, 100]")
        low, high = config.resize_scale
        if not 0 < low <= high:
            raise ValueError("resize_scale must be a positive ordered range")
        low, high = config.tone_strength
        if not 0 <= low <= high <= 1:
            raise ValueError("tone_strength must be an ordered range in [0, 1]")
        return config


def apply_benign_augmentation(
    rgb: np.ndarray, rng: np.random.Generator, config: BenignAugmentConfig | None = None
) -> tuple[np.ndarray, list[str]]:
    config = config or BenignAugmentConfig()
    image = np.asarray(rgb, dtype=np.uint8).copy()
    if rng.random() >= config.probability:
        return image, []
    operations: list[str] = []
    if rng.random() < config.tone_probability:
        strength = float(rng.uniform(*config.tone_strength))
        gamma = float(np.exp(rng.uniform(-strength, strength)))
        gain = float(rng.uniform(1.0 - strength / 2, 1.0 + strength / 2))
        channel_gain = rng.uniform(1.0 - strength / 4, 1.0 + strength / 4, size=3)
        contrast = float(rng.uniform(1.0 - strength / 2, 1.0 + strength / 2))
        tone = (image.astype(np.float32) / 255.0) ** gamma
        tone = (tone - 0.5) * contrast + 0.5
        image = np.clip(255.0 * tone * gain * channel_gain, 0, 255).astype(np.uint8)
        operations.append("global_tone")
    if rng.random() < config.denoise_probability:
        image = cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 5, 15)
        operations.append("denoise")
    if rng.random() < config.sharpen_probability:
        blurred = cv2.GaussianBlur(image, (0, 0), 0.8)
        image = cv2.addWeighted(image, 1.25, blurred, -0.25, 0)
        operations.append("sharpen")
    if rng.random() < config.blur_probability:
        image = cv2.GaussianBlur(image, (3, 3), 0.65)
        operations.append("blur")
    if rng.random() < config.resize_probability:
        height, width = image.shape[:2]
        scale = float(rng.uniform(*config.resize_scale))
        interpolation = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
        image = cv2.resize(image, (max(32, round(width * scale)), max(32, round(height * scale))), interpolation=interpolation)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        operations.append("resize")
    choice = float(rng.random())
    if choice < config.jpeg_probability + config.webp_probability:
        is_webp = choice >= config.jpeg_probability
        extension = ".webp" if is_webp else ".jpg"
        low, high = config.webp_quality if is_webp else config.jpeg_quality
        quality = int(rng.integers(low, high + 1))
        parameters = [cv2.IMWRITE_WEBP_QUALITY, quality] if is_webp else [cv2.IMWRITE_JPEG_QUALITY, quality]
        ok, encoded = cv2.imencode(extension, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), parameters)
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            image = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            operations.append("webp" if is_webp else "jpeg")
    return image, operations

