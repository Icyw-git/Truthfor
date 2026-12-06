from __future__ import annotations

import cv2
import numpy as np

from ..types import CheckResult


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """YCbCr + HSV skin mask; returns a soft 0..1 mask."""
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y_channel, cr_channel, cb_channel = cv2.split(ycrcb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue, saturation, value = cv2.split(hsv)

    ycbcr_rule = (
        (cr_channel >= 135)
        & (cr_channel <= 175)
        & (cb_channel >= 80)
        & (cb_channel <= 128)
        & (y_channel >= 40)
    )
    hsv_rule = (hue <= 22) & (saturation >= 25) & (saturation <= 145) & (value >= 55)
    mask = (ycbcr_rule & hsv_rule).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = _keep_large_components(mask)
    mask = cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0
    return np.clip(mask, 0.0, 1.0)


def _keep_large_components(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return mask
    total = float(mask.sum()) / 255.0
    minimum = max(250.0, total * 0.08)
    kept = np.zeros_like(mask)
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= minimum:
            kept[labels == index] = 255
    return kept


def luminance_conditioned_texture(
    gray: np.ndarray, local_hf: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Expected fine-scale texture for each pixel, matched by luminance."""
    bins = 12
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(gray.ravel(), edges) - 1, 0, bins - 1).reshape(gray.shape)
    background = mask < 0.2
    expected = np.zeros(bins, dtype=np.float32)
    for index in range(bins):
        selected = background & (indices == index)
        expected[index] = float(np.median(local_hf[selected])) if selected.sum() > 20 else np.nan
    known = np.flatnonzero(~np.isnan(expected))
    if known.size == 0:
        fallback = float(np.median(local_hf[background])) if background.any() else 1e-4
        expected[:] = fallback
    else:
        expected = np.interp(np.arange(bins), known, expected[known]).astype(np.float32)
    return expected[indices]


def analyze_skin_texture(rgb: np.ndarray, mask: np.ndarray) -> CheckResult:
    if float(mask.mean()) < 0.002:
        return CheckResult(
            key="skin",
            name="皮肤纹理",
            score=0.45,
            weight=0.20,
            summary="未检测到足够的皮肤区域",
            details={"skin_fraction": round(float(mask.mean()), 4)},
            evidence={"skin": np.zeros(rgb.shape[:2], dtype=np.float32)},
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), 1.4)
    local_hf = cv2.boxFilter(np.abs(highpass), -1, (9, 9))
    expected = luminance_conditioned_texture(gray, local_hf, mask)
    ratio = local_hf / np.maximum(expected, 1e-5)
    ratio = np.clip(ratio, 0.0, 3.0)

    core = cv2.erode((mask > 0.6).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if core.sum() < 64:
        core = mask > 0.35
    skin_pixels = core
    skin_ratio = ratio[skin_pixels]
    median_ratio = float(np.median(skin_ratio))
    flat_fraction = float(np.mean(skin_ratio < 0.40))

    ratio_drop = max(0.0, 1.0 - median_ratio)
    score = float(np.clip(0.22 + 2.8 * flat_fraction + 0.25 * ratio_drop, 0.0, 1.0))
    heat = mask * np.clip(1.0 - ratio / 0.9, 0.0, 1.0)

    summary = (
        "皮肤高频纹理相对同亮度非皮肤区域明显偏低，符合磨皮/美颜"
        if score >= 0.62
        else "皮肤纹理与亮度基线接近"
    )
    return CheckResult(
        key="skin",
        name="皮肤纹理",
        score=score,
        weight=0.20,
        summary=summary,
        details={
            "skin_fraction": round(float(mask.mean()), 4),
            "median_hf_ratio": round(median_ratio, 3),
            "flat_fraction": round(flat_fraction, 3),
        },
        evidence={"skin": heat},
    )
