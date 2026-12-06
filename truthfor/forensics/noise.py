from __future__ import annotations

import cv2
import numpy as np

from ..types import CheckResult
from ..visualize import block_reduce, resize_to


def noise_sigma_map(gray: np.ndarray, block: int = 16) -> tuple[np.ndarray, tuple[int, int]]:
    highpass = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    abs_highpass = np.abs(highpass)
    return block_reduce(abs_highpass, block, reducer="median")


def _luminance_baseline(
    luminance: np.ndarray, sigma: np.ndarray, valid: np.ndarray, bins: int = 12
) -> np.ndarray:
    edges = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(luminance.ravel(), edges) - 1, 0, bins - 1)
    flat_sigma = sigma.ravel()
    flat_valid = valid.ravel()
    baseline = np.full(bins, np.nan, dtype=np.float32)
    for index in range(bins):
        selected = flat_valid & (indices == index)
        if selected.sum() >= 4:
            baseline[index] = float(np.median(flat_sigma[selected]))
    known = np.flatnonzero(~np.isnan(baseline))
    if known.size == 0:
        fallback_pool = flat_sigma[flat_valid] if flat_valid.any() else flat_sigma
        return np.full(bins, float(np.median(fallback_pool)))
    return np.interp(np.arange(bins), known, baseline[known]).astype(np.float32)


def analyze_noise(rgb: np.ndarray, skin_mask: np.ndarray) -> CheckResult:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    sigma, (block, _) = noise_sigma_map(gray, block=16)
    sigma *= 1.4826

    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.hypot(gradient_x, gradient_y)
    gradient_blocks, _ = block_reduce(gradient, block)
    luminance_blocks, _ = block_reduce(gray, block)
    skin_blocks, _ = block_reduce((skin_mask > 0.5).astype(np.float32), block)

    valid = (gradient_blocks > 0.012) & (sigma > 1e-5)
    if valid.sum() < 6:
        return CheckResult(
            key="noise",
            name="噪声一致性",
            score=0.45,
            weight=0.18,
            summary="图像纹理过少，无法可靠估计噪声",
            details={"valid_blocks": int(valid.sum())},
            evidence={"noise": np.zeros_like(gray)},
        )

    baseline = _luminance_baseline(luminance_blocks, sigma, valid & (skin_blocks < 0.2))
    bin_index = np.clip(
        (np.digitize(luminance_blocks, np.linspace(0, 1, 13)) - 1), 0, 11
    )
    expected = baseline[bin_index]
    ratio = sigma / np.maximum(expected, 1e-5)
    ratio = np.clip(ratio, 0.0, 3.0)

    skin_blocks_mask = skin_blocks > 0.25
    skin_ratios = ratio[valid & skin_blocks_mask]
    all_ratios = ratio[valid]
    if skin_ratios.size >= 6:
        deficit = float(np.mean(skin_ratios < 0.45))
        strong_deficit = float(np.mean(skin_ratios < 0.28))
        median_ratio = float(np.median(skin_ratios))
        scope = "skin"
    else:
        deficit = float(np.mean(all_ratios < 0.40))
        strong_deficit = float(np.mean(all_ratios < 0.24))
        median_ratio = float(np.median(all_ratios))
        scope = "global"

    score = float(np.clip(0.30 + 3.0 * strong_deficit + 1.3 * deficit, 0.0, 1.0))
    heat = np.clip(1.0 - ratio / 1.2, 0.0, 1.0)
    if scope == "skin":
        heat *= (skin_blocks > 0.1).astype(np.float32)
    heat = resize_to(heat, gray.shape)

    summary = (
        "皮肤/局部区域噪声显著低于同亮度基线，符合磨皮或涂抹"
        if score >= 0.62
        else "噪声强度与亮度基线基本一致"
    )
    return CheckResult(
        key="noise",
        name="噪声一致性",
        score=score,
        weight=0.18,
        summary=summary,
        details={
            "scope": scope,
            "median_ratio": round(median_ratio, 3),
            "deficit_fraction": round(deficit, 3),
            "strong_deficit_fraction": round(strong_deficit, 3),
            "valid_blocks": int(valid.sum()),
        },
        evidence={"noise": heat},
    )
