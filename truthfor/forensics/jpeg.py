from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from ..imageio import ImageBundle
from ..types import CheckResult


def _grid_strength(gray: np.ndarray, axis: int, offset: int) -> float:
    """Mean absolute 1-pixel difference on an 8-pixel grid offset."""
    if axis == 1:
        diff = np.abs(np.diff(gray, axis=1))
        indices = np.arange(diff.shape[1])
        columns = indices[(indices - offset) % 8 == 7]
        return float(diff[:, columns].mean()) if columns.size else 0.0
    diff = np.abs(np.diff(gray, axis=0))
    indices = np.arange(diff.shape[0])
    rows = indices[(indices - offset) % 8 == 7]
    return float(diff[rows, :].mean()) if rows.size else 0.0


def analyze_jpeg(bundle: ImageBundle) -> CheckResult:
    gray = cv2.cvtColor(bundle.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    details: dict[str, object] = {"format": bundle.format}

    if bundle.format not in ("JPEG", "JPG", "MPO"):
        return CheckResult(
            key="jpeg",
            name="JPEG 压缩痕迹",
            score=0.45,
            weight=0.08,
            summary="输入不是 JPEG，双压缩线索不适用",
            details=details,
        )

    try:
        with Image.open(bundle.path) as image:
            quantization = getattr(image, "quantization", {}) or {}
    except (OSError, ValueError):
        quantization = {}
    details["quantization_tables"] = len(quantization)
    if quantization:
        table_values = np.concatenate([np.asarray(v, dtype=np.float32) for v in quantization.values()])
        details["quantization_mean"] = round(float(table_values.mean()), 3)
        details["quantization_max"] = int(table_values.max())

    horizontal = [_grid_strength(gray, axis=1, offset=i) for i in range(8)]
    vertical = [_grid_strength(gray, axis=0, offset=i) for i in range(8)]
    main = max(horizontal[0], vertical[0]) + 1e-5
    shifted = max(max(horizontal[1:]), max(vertical[1:]))
    shifted_ratio = shifted / main
    details["grid_offset_ratio"] = round(shifted_ratio, 3)

    score = float(np.clip(0.38 + (shifted_ratio - 0.55) * 0.9, 0.0, 0.82))
    summary = (
        "存在偏移的 8×8 分块峰值，可能有二次压缩"
        if shifted_ratio > 0.75
        else "未见明显的二次压缩网格"
    )
    return CheckResult(
        key="jpeg",
        name="JPEG 压缩痕迹",
        score=score,
        weight=0.08,
        summary=summary,
        details=details,
    )
