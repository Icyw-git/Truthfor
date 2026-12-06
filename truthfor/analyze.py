from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .forensics.ela import analyze_ela
from .forensics.jpeg import analyze_jpeg
from .forensics.metadata import analyze_metadata
from .forensics.noise import analyze_noise
from .forensics.resample import analyze_resampling
from .forensics.skin import analyze_skin_texture, skin_mask
from .forensics.tone import analyze_tone
from .imageio import gray_float, read_image, resize_mask
from .types import AnalysisReport, CheckResult

VERDICT_HIGH = 0.80
VERDICT_MEDIUM = 0.62
VERDICT_LOW = 0.40


def analyze_image(path: str | Path) -> AnalysisReport:
    bundle = read_image(path)
    rgb = bundle.rgb
    mask = skin_mask(rgb)
    gray = gray_float(rgb)

    checks = [
        analyze_metadata(bundle),
        analyze_skin_texture(rgb, mask),
        analyze_noise(rgb, mask),
        analyze_resampling(_downscale_for_spectrum(gray)),
        analyze_tone(rgb, mask),
        analyze_ela(rgb),
        analyze_jpeg(bundle),
    ]

    probability = _fuse(checks)
    metadata_check = next(check for check in checks if check.key == "metadata")
    probability = _apply_metadata_override(probability, metadata_check)
    verdict = _verdict(probability)
    confidence = _confidence(probability, checks)
    tamper_map = _tamper_map(checks, rgb.shape[:2])
    tags = _retouch_types(checks)

    notes = [
        "结论是概率判断，不构成司法鉴定；社交平台二次压缩会削弱证据。",
        "没有元数据不等于未修图，元数据也可能被删除或伪造。",
        "热力图只表示相对可疑程度，需要结合原图与来源判断。",
    ]
    if not metadata_check.details.get("c2pa_present"):
        notes.append("未检测到 C2PA 内容凭证。")

    summary = (
        f"{verdict}（概率 {probability:.0%}）。"
        f"主要依据：{_top_evidence(checks)}。"
    )
    return AnalysisReport(
        path=str(path),
        width=bundle.width,
        height=bundle.height,
        format=bundle.format,
        probability=probability,
        verdict=verdict,
        confidence=confidence,
        summary=summary,
        checks=checks,
        metadata={
            "software": metadata_check.details.get("software", ""),
            "make": metadata_check.details.get("make", ""),
            "model": metadata_check.details.get("model", ""),
            "c2pa_present": metadata_check.details.get("c2pa_present", False),
        },
        tamper_map=tamper_map,
        notes=notes,
        tags=tags,
    )


def _fuse(checks: list[CheckResult]) -> float:
    weight_sum = sum(check.weight for check in checks)
    weighted = sum(check.score * check.weight for check in checks) / max(weight_sum, 1e-6)
    by_key = {check.key: check for check in checks}
    skin = by_key.get("skin")
    tone = by_key.get("tone")
    noise = by_key.get("noise")
    if skin and tone and skin.score >= 0.70 and tone.score >= 0.70:
        weighted += 0.06
    if skin and noise and skin.score >= 0.70 and noise.score >= 0.60:
        weighted += 0.03
    logit = (weighted - 0.52) / 0.10
    return float(1.0 / (1.0 + np.exp(-logit)))


def _downscale_for_spectrum(gray: np.ndarray, max_side: int = 1024) -> np.ndarray:
    height, width = gray.shape[:2]
    scale = max_side / float(max(height, width))
    if scale >= 1.0:
        return gray
    return cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))))


def _apply_metadata_override(probability: float, metadata: CheckResult) -> float:
    details = metadata.details
    if details.get("software_hit") or details.get("ai_marker"):
        return max(probability, 0.93)
    thumbnail = details.get("thumbnail", {})
    if thumbnail.get("found") and thumbnail.get("ssim", 1.0) < 0.55:
        return max(probability, 0.72)
    return probability


def _verdict(probability: float) -> str:
    if probability >= VERDICT_HIGH:
        return "高度疑似修图"
    if probability >= VERDICT_MEDIUM:
        return "疑似修图"
    if probability >= VERDICT_LOW:
        return "证据不足或轻微处理"
    return "未见明显修图痕迹"


def _confidence(probability: float, checks: list[CheckResult]) -> str:
    supporting = sum(check.score >= 0.60 for check in checks)
    contradicting = sum(check.score <= 0.45 for check in checks)
    if probability >= 0.78 and supporting >= 2:
        return "较高"
    if probability <= 0.30 and contradicting >= 3:
        return "较高"
    if 0.44 <= probability <= 0.64:
        return "低"
    return "中等"


def _top_evidence(checks: list[CheckResult], limit: int = 3) -> str:
    ranked = sorted(checks, key=lambda check: check.score * check.weight, reverse=True)
    return "、".join(f"{check.name} {check.score:.0%}" for check in ranked[:limit])


def _retouch_types(checks: list[CheckResult]) -> list[str]:
    by_key = {check.key: check for check in checks}
    tags: list[str] = []
    if by_key["tone"].score >= 0.65:
        tags.append("美白/提亮")
    if by_key["skin"].score >= 0.62:
        tags.append("磨皮/美颜")
    if by_key["noise"].score >= 0.65 and "磨皮/美颜" not in tags:
        tags.append("局部降噪/涂抹")
    if by_key["resample"].score >= 0.65:
        tags.append("缩放/液化")
    if by_key["jpeg"].score >= 0.70:
        tags.append("二次压缩")
    software = by_key["metadata"].details.get("software", "")
    if software:
        tags.append(f"软件处理（{software}）")
    return tags or ["未发现明确修图类型"]


def _tamper_map(checks: list[CheckResult], shape: tuple[int, int]) -> np.ndarray | None:
    weights = {"skin": 1.0, "noise": 0.9, "ela": 0.45, "tone": 0.35}
    combined = np.zeros(shape, dtype=np.float32)
    total = 0.0
    for check in checks:
        if check.key not in weights:
            continue
        for heat in check.evidence.values():
            resized = resize_mask(heat, shape)
            combined += np.clip(resized, 0, 1) * weights[check.key]
            total += weights[check.key]
    if total == 0:
        return None
    combined /= total
    combined = cv2.GaussianBlur(combined, (0, 0), 3.0)
    return np.clip(combined, 0.0, 1.0)
