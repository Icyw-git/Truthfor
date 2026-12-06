from __future__ import annotations

import cv2
import numpy as np


def normalize01(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    lo, hi = np.percentile(data, [low, high])
    if hi - lo < 1e-6:
        return np.zeros_like(data, dtype=np.float32)
    return np.clip((data - lo) / (hi - lo), 0.0, 1.0)


def heatmap_rgb(array: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    normalized = (normalize01(array, low, high) * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def overlay_heatmap(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    base = np.asarray(rgb, dtype=np.float32)
    color = heatmap_rgb(heat).astype(np.float32)
    weight = np.clip(normalize01(heat, 0, 99) * alpha, 0, alpha)[..., None]
    blended = base * (1.0 - weight) + color * weight
    return np.clip(blended, 0, 255).astype(np.uint8)


def block_reduce(
    array: np.ndarray, block: int, reducer: str = "mean"
) -> tuple[np.ndarray, tuple[int, int]]:
    """Reduce an image to non-overlapping blocks without dropping the border."""
    data = np.asarray(array, dtype=np.float32)
    height = (data.shape[0] // block) * block
    width = (data.shape[1] // block) * block
    if height == 0 or width == 0:
        return data[None, ...], (1, 1)
    cropped = data[:height, :width]
    reshaped = cropped.reshape(height // block, block, width // block, block)
    if reducer == "median":
        reduced = np.median(reshaped, axis=(1, 3))
    elif reducer == "max":
        reduced = reshaped.max(axis=(1, 3))
    else:
        reduced = reshaped.mean(axis=(1, 3))
    return reduced.astype(np.float32), (block, block)


def resize_to(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if array.shape[:2] == shape:
        return array
    return cv2.resize(array, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
