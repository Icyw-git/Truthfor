from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image

from ..imageio import read_image
from .landmarks import FaceLandmarks
from .pairs import build_pair_manifest


def _split_candidates(image: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray]]:
    height, width = image.shape[:2]
    if width > height * 1.15:
        return [("horizontal", image[:, : width // 2], image[:, width // 2 :])]
    if height > width * 1.15:
        return [("vertical", image[: height // 2], image[height // 2 :])]
    return []


def _registration_score(original: np.ndarray, edited: np.ndarray, landmarks: FaceLandmarks) -> tuple[float, np.ndarray]:
    size = (512, 512)
    source = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
    target = cv2.resize(edited, size, interpolation=cv2.INTER_AREA)
    before = landmarks.detect(source)
    after = landmarks.detect(target)
    if before is None or after is None:
        return 0.0, edited
    indices = [33, 133, 362, 263, 1, 61, 291, 152, 234, 454]
    transform, inliers = cv2.estimateAffinePartial2D(
        after[indices], before[indices], method=cv2.RANSAC, ransacReprojThreshold=8.0
    )
    if transform is None:
        return 0.0, edited
    height, width = edited.shape[:2]
    aligned = cv2.warpAffine(edited, transform, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return float(inliers.mean()), aligned


def ingest_comparisons(
    metadata_path: str | Path,
    data_root: str | Path,
    model_path: str | Path,
) -> Path:
    """Download referenced comparison images, split and register before/after panels."""

    data_root = Path(data_root).resolve()
    raw_root = data_root / "raw_web_pairs"
    raw_root.mkdir(parents=True, exist_ok=True)
    provenance_root = data_root / "web_references"
    provenance_root.mkdir(parents=True, exist_ok=True)
    entries = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    detector = FaceLandmarks(model_path)
    session = requests.Session()
    count = 0
    provenance = []
    for entry in entries:
        for position, item in enumerate(entry["images"], 1):
            if not item.get("comparison", True):
                continue
            sample_id = f"{entry['note_id']}_{position:02d}"
            response = session.get(item["url"], timeout=60)
            response.raise_for_status()
            raw_path = provenance_root / f"{sample_id}.webp"
            raw_path.write_bytes(response.content)
            image = read_image(raw_path).rgb
            candidates = _split_candidates(image)
            if not candidates:
                continue
            layout, before, after = candidates[0]
            score, aligned = _registration_score(before, after, detector)
            before_path = raw_root / f"{sample_id}_before.png"
            after_path = raw_root / f"{sample_id}_after.png"
            Image.fromarray(before).save(before_path)
            Image.fromarray(aligned).save(after_path)
            provenance.append({
                "sample_id": sample_id, "source_url": item["url"], "note_url": entry["url"],
                "author": entry.get("author"), "title": entry.get("title"), "layout": layout,
                "landmark_inlier_ratio": score, "retrieved_at": entry.get("retrieved_at"),
            })
            count += 1
            print(f"[{count}] {sample_id}: {layout}, inliers={score:.2f}", flush=True)
    (provenance_root / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    if not count:
        raise ValueError("no usable comparison candidates")
    return build_pair_manifest(raw_root, data_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest referenced social-media before/after comparison images")
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--model", default="data/models/face_landmarker.task")
    args = parser.parse_args()
    print(ingest_comparisons(args.metadata, args.data_root, args.model))


if __name__ == "__main__":
    main()
