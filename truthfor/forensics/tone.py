from __future__ import annotations

import cv2
import numpy as np

from ..types import CheckResult


def analyze_tone(rgb: np.ndarray, mask: np.ndarray) -> CheckResult:
    if float(mask.mean()) < 0.002:
        return CheckResult(
            key="tone",
            name="肤色与高光",
            score=0.45,
            weight=0.08,
            summary="未检测到足够的皮肤区域",
            details={},
        )

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    value = hsv[..., 2].astype(np.float32) / 255.0
    saturation = hsv[..., 1].astype(np.float32) / 255.0
    skin = mask > 0.35

    mean_value = float(np.median(value[skin]))
    mean_saturation = float(np.median(saturation[skin]))
    clipped_fraction = float(np.mean(value[skin] > 0.97))

    brightness_excess = float(np.clip((mean_value - 0.72) / 0.15, 0.0, 1.0))
    desaturation = float(np.clip((0.20 - mean_saturation) / 0.12, 0.0, 1.0))
    clipping = float(np.clip((clipped_fraction - 0.01) / 0.15, 0.0, 1.0))

    score = float(
        np.clip(
            0.35 + 0.35 * brightness_excess + 0.30 * clipping + 0.10 * desaturation,
            0.0,
            1.0,
        )
    )
    heat = mask * np.clip(
        brightness_excess * 0.6 + desaturation * 0.2 + clipping * 0.6, 0.0, 1.0
    )
    summary = (
        "皮肤整体偏亮、色彩饱和度偏低，符合美白/提亮特征"
        if score >= 0.6
        else "肤色亮度与饱和度处于常见范围"
    )
    return CheckResult(
        key="tone",
        name="肤色与高光",
        score=score,
        weight=0.12,
        summary=summary,
        details={
            "skin_median_value": round(mean_value, 3),
            "skin_median_saturation": round(mean_saturation, 3),
            "clipped_skin_fraction": round(clipped_fraction, 4),
        },
        evidence={"tone": heat},
    )
