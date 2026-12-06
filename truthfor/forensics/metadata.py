from __future__ import annotations

import io
from typing import Any

import numpy as np
import piexif
from PIL import Image
from skimage.metrics import structural_similarity

from ..imageio import ImageBundle
from ..types import CheckResult

RETOUCH_SOFTWARE = (
    "photoshop",
    "lightroom",
    "snapseed",
    "meitu",
    "美图",
    "faceapp",
    "facetune",
    "picsart",
    "retouch",
    "youcam",
    "beautyplus",
    "airbrush",
    "天天p图",
    "醒图",
    "b612",
    "剪映",
    "capcut",
    "pixlr",
    "affinity photo",
    "pixelmator",
    "gimp",
    "luminar",
    "rembrandt",
)

AI_MARKERS = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "ai generated",
    "generative fill",
)


def analyze_metadata(bundle: ImageBundle) -> CheckResult:
    details: dict[str, Any] = {}
    tags, thumbnail_bytes = _load_exif(bundle)

    software = tags.get("software", "")
    make = tags.get("make", "")
    model = tags.get("model", "")
    artist = tags.get("artist", "")
    date = tags.get("datetime", "")

    details.update(
        {
            "software": software,
            "make": make,
            "model": model,
            "artist": artist,
            "datetime": date,
            "c2pa_present": _has_c2pa(bundle.raw),
            "xmp_present": b"<x:xmpmeta" in bundle.raw or b"<xmpmeta" in bundle.raw,
        }
    )

    software_hit = _software_hit(software)
    details["software_hit"] = software_hit

    xmp_text = _extract_printable_xmp(bundle.raw)
    ai_hit = next((marker for marker in AI_MARKERS if marker in xmp_text.lower()), None)
    details["ai_marker"] = ai_hit

    thumbnail, thumbnail_note = _thumbnail_check(bundle, thumbnail_bytes)
    details["thumbnail"] = thumbnail_note

    if software_hit:
        score = 0.98
        summary = f"EXIF Software 指向修图软件：{software}"
    elif ai_hit:
        score = 0.95
        summary = f"XMP 含生成/重绘标记：{ai_hit}"
    elif thumbnail and thumbnail.get("ssim", 1.0) < 0.55:
        score = 0.74
        summary = "EXIF 内嵌缩略图与主图差异很大，可能编辑后未更新缩略图"
    elif thumbnail and thumbnail.get("ssim", 1.0) < 0.72:
        score = 0.58
        summary = "EXIF 缩略图与主图存在中等差异"
    else:
        score = 0.42
        summary = "未发现明确的软件/编辑历史线索（不代表未修图）"

    if details["c2pa_present"]:
        details["note"] = "检测到 C2PA/JUMBF 容器，可用内容凭证工具进一步验证签名与编辑历史。"

    return CheckResult(
        key="metadata",
        name="元数据与来源",
        score=score,
        weight=0.24,
        summary=summary,
        details=details,
    )


def _clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "ignore").strip("\x00 ").strip()
    return str(value).strip("\x00 ").strip()


def _software_hit(software: str) -> str | None:
    lowered = software.lower()
    if not lowered:
        return None
    for name in RETOUCH_SOFTWARE:
        if name in lowered:
            return name
    return None


def _has_c2pa(raw: bytes) -> bool:
    return b"c2pa" in raw[: 4 * 1024 * 1024].lower()


def _extract_printable_xmp(raw: bytes) -> str:
    start = raw.find(b"<x:xmpmeta")
    if start < 0:
        start = raw.find(b"<xmpmeta")
    if start < 0:
        return ""
    window = raw[start : start + 200_000]
    return window.decode("latin-1", "ignore")


def _load_exif(bundle: ImageBundle) -> tuple[dict[str, str], bytes | None]:
    """Read EXIF through piexif, falling back to Pillow for non-JPEG files."""
    tags: dict[str, str] = {}
    thumbnail: bytes | None = None
    try:
        data = piexif.load(bundle.path)
        zeroth = data.get("0th", {})
        exif_ifd = data.get("Exif", {})
        tags = {
            "software": _clean(zeroth.get(piexif.ImageIFD.Software)),
            "make": _clean(zeroth.get(piexif.ImageIFD.Make)),
            "model": _clean(zeroth.get(piexif.ImageIFD.Model)),
            "artist": _clean(zeroth.get(piexif.ImageIFD.Artist)),
            "datetime": _clean(zeroth.get(piexif.ImageIFD.DateTime)),
            "datetime_original": _clean(exif_ifd.get(piexif.ExifIFD.DateTimeOriginal)),
        }
        thumbnail = data.get("thumbnail") or None
    except (OSError, ValueError, piexif.InvalidImageDataError):
        exif = bundle.pil.getexif()
        tags = {
            "software": _clean(exif.get(305, "")),
            "make": _clean(exif.get(271, "")),
            "model": _clean(exif.get(272, "")),
            "artist": _clean(exif.get(315, "")),
            "datetime": _clean(exif.get(306, "")),
            "datetime_original": "",
        }
    return tags, thumbnail


def _thumbnail_check(
    bundle: ImageBundle, thumb_bytes: bytes | None
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    if not thumb_bytes:
        return None, {"found": False}
    try:
        thumb = Image.open(io.BytesIO(thumb_bytes)).convert("RGB")
    except (OSError, ValueError) as exc:  # pragma: no cover - malformed files
        return None, {"found": True, "error": str(exc)}

    main_small = bundle.pil.resize(thumb.size, Image.Resampling.LANCZOS)
    main = np.asarray(main_small.convert("L"), dtype=np.float32)
    thumb_gray = np.asarray(thumb.convert("L"), dtype=np.float32)
    if min(main.shape) < 8:
        return None, {"found": True, "error": "thumbnail too small"}
    ssim = float(structural_similarity(main, thumb_gray, data_range=255))
    diff = float(np.mean(np.abs(main - thumb_gray)) / 255.0)
    return (
        {"ssim": ssim, "mean_abs_diff": diff, "width": thumb.width, "height": thumb.height},
        {
            "found": True,
            "width": thumb.width,
            "height": thumb.height,
            "ssim": round(ssim, 4),
            "mean_abs_diff": round(diff, 4),
        },
    )
