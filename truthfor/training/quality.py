from __future__ import annotations

import argparse
import hashlib
import html
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from ..imageio import read_image
from .manifest import load_manifest, resolve_record_path, write_manifest


def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _paired_metrics(original: np.ndarray, edited: np.ndarray) -> dict[str, float]:
    if original.shape != edited.shape:
        raise ValueError("paired dimensions differ")
    height, width = original.shape[:2]
    scale = min(1.0, 512.0 / max(height, width))
    if scale < 1.0:
        size = (round(width * scale), round(height * scale))
        original = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
        edited = cv2.resize(edited, size, interpolation=cv2.INTER_AREA)
    before = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    after = cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY)
    difference = np.abs(before.astype(np.float32) - after.astype(np.float32)) / 255.0
    before_edges = cv2.Canny(before, 80, 160)
    after_edges = cv2.Canny(after, 80, 160)
    flow = cv2.calcOpticalFlowFarneback(before, after, None, 0.5, 3, 21, 3, 5, 1.2, 0)
    return {
        "pair_ssim": float(structural_similarity(before, after, data_range=255)),
        "pair_mae": float(difference.mean()),
        "changed_fraction": float((difference > 0.08).mean()),
        "edge_iou": float(np.logical_and(before_edges > 0, after_edges > 0).sum() / max(1, np.logical_or(before_edges > 0, after_edges > 0).sum())),
        "motion_p95": float(np.percentile(np.linalg.norm(flow, axis=2), 95)),
        "sharpness_ratio": float(_sharpness(after) / max(_sharpness(before), 1e-6)),
        "texture_ratio": float(cv2.GaussianBlur(after, (0, 0), 1).std() / max(cv2.GaussianBlur(before, (0, 0), 1).std(), 1e-6)),
    }


def assess_record(record: dict, manifest_path: str | Path, data_root: str | Path | None) -> dict:
    path = resolve_record_path(record, manifest_path, data_root)
    bundle = read_image(path)
    image = bundle.rgb
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    metrics = {
        "width": width,
        "height": height,
        "megapixels": round(width * height / 1e6, 3),
        "sharpness": _sharpness(gray),
        "exposure_mean": float(gray.mean() / 255.0),
        "clipped_fraction": float(((gray <= 3) | (gray >= 252)).mean()),
        "sha256": hashlib.sha256(bundle.raw).hexdigest(),
    }
    reasons = []
    if min(width, height) < 256:
        reasons.append("too_small")
    if metrics["sharpness"] < 15:
        reasons.append("blur_or_flat")
    if metrics["clipped_fraction"] > 0.25:
        reasons.append("exposure_clipping")

    pair_path = record.get("pair_path")
    if pair_path:
        pair_record = {"path": pair_path}
        source = read_image(resolve_record_path(pair_record, manifest_path, data_root)).rgb
        metrics.update(_paired_metrics(source, image))
        if metrics["pair_ssim"] < 0.25 or metrics["edge_iou"] < 0.12:
            reasons.append("pair_misaligned")
        if metrics["pair_mae"] < 0.001 and metrics["changed_fraction"] < 0.001:
            reasons.append("pair_no_change")
        if metrics["changed_fraction"] > 0.65 and metrics["pair_ssim"] < 0.5:
            reasons.append("pair_excessive_change")
    return {**metrics, "reject_reasons": reasons}


def assess_dataset(
    manifest_path: str | Path,
    data_root: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    records = load_manifest(manifest_path)
    assessed = []
    for index, record in enumerate(records, 1):
        try:
            quality = assess_record(record, manifest_path, data_root)
        except (OSError, ValueError) as error:
            quality = {"reject_reasons": ["unreadable_or_invalid_pair"], "error": str(error)}
        assessed.append({**record, "quality": quality})
        if index % 100 == 0:
            print(f"quality: {index}/{len(records)}", flush=True)

    destination = Path(output_dir) if output_dir else Path(manifest_path).with_suffix(".quality")
    destination.mkdir(parents=True, exist_ok=True)
    write_manifest(assessed, destination / "all.jsonl")
    accepted = [record for record in assessed if not record["quality"]["reject_reasons"]]
    rejected = [record for record in assessed if record["quality"]["reject_reasons"]]
    if accepted:
        write_manifest(accepted, destination / "accepted.jsonl")
    if rejected:
        write_manifest(rejected, destination / "rejected.jsonl")
    reason_counts = Counter(reason for record in rejected for reason in record["quality"]["reject_reasons"])
    duplicate_groups = [key for key, count in Counter(
        record["quality"].get("sha256") for record in accepted if record["quality"].get("sha256")
    ).items() if count > 1]
    summary = {
        "source_manifest": str(manifest_path),
        "images": len(assessed),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "reject_reasons": dict(reason_counts),
        "duplicate_sha256_groups": duplicate_groups,
        "accepted_manifest": str(destination / "accepted.jsonl"),
        "rejected_manifest": str(destination / "rejected.jsonl"),
        "note": "Quality filtering is not face recognition or label verification; review rejected samples before final deletion.",
    }
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    cards = []
    for record in rejected[:100]:
        path = resolve_record_path(record, manifest_path, data_root).resolve()
        reasons = ", ".join(record["quality"]["reject_reasons"])
        cards.append(
            f'<figure><img src="{html.escape(path.as_uri())}" loading="lazy">'
            f'<figcaption>{html.escape(record["sample_id"])}<br>{html.escape(reasons)}</figcaption></figure>'
        )
    (destination / "review.html").write_text(
        "<!doctype html><meta charset=\"utf-8\"><title>TruthFor quality review</title>"
        "<style>body{font:14px sans-serif;background:#181818;color:#eee}main{display:grid;"
        "grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:16px}figure{margin:0}"
        "img{width:100%;height:220px;object-fit:contain;background:#333}</style><main>"
        + "".join(cards) + "</main>",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Assess image and paired-data quality without changing labels")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    print(json.dumps(assess_dataset(args.manifest, args.data_root, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
