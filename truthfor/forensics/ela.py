from __future__ import annotations

import cv2
import numpy as np

from ..types import CheckResult
from ..visualize import block_reduce


def jpeg_roundtrip(rgb: np.ndarray, quality: int) -> np.ndarray:
    bgr = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def error_level_map(rgb: np.ndarray, quality: int = 90, gain: float = 18.0) -> np.ndarray:
    """Amplified difference after recompression; classic ELA visualization."""
    original = np.asarray(rgb, dtype=np.float32)
    recompressed = jpeg_roundtrip(rgb, quality).astype(np.float32)
    difference = np.abs(original - recompressed).mean(axis=2)
    return np.clip(difference * gain / 255.0, 0.0, 1.0)


def analyze_ela(rgb: np.ndarray) -> CheckResult:
    ela = error_level_map(rgb)
    blocks, _ = block_reduce(ela, 8)
    median = float(np.median(blocks))
    p95 = float(np.percentile(blocks, 95))
    ratio = p95 / (median + 1e-5)
    hotspot_fraction = float(np.mean(blocks > max(0.18, median * 3.5)))

    score = float(np.clip(0.35 + (ratio - 3.0) / 9.0 + hotspot_fraction * 1.1, 0.0, 1.0))
    summary = (
        "局部重压缩响应差异明显，存在可疑区域"
        if score >= 0.62
        else "未发现明显的高误差局部区域"
    )
    return CheckResult(
        key="ela",
        name="ELA 重压缩误差",
        score=score,
        weight=0.08,
        summary=summary,
        details={
            "block_p95_over_median": round(ratio, 3),
            "hotspot_fraction": round(hotspot_fraction, 4),
        },
        evidence={"ela": ela},
    )
