from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..imageio import read_image
from ..training.manifest import write_manifest
from ..training.quality import assess_record


def _aligned_metrics(original: np.ndarray, edited: np.ndarray) -> tuple[np.ndarray, float, float]:
    if original.shape != edited.shape:
        raise ValueError("before/after images must have identical dimensions")
    height, width = original.shape[:2]
    scale = min(1.0, 512 / max(height, width))
    size = (round(width * scale), round(height * scale))
    before = cv2.resize(original, size, interpolation=cv2.INTER_AREA)
    after = cv2.resize(edited, size, interpolation=cv2.INTER_AREA)
    before_gray = cv2.cvtColor(before, cv2.COLOR_RGB2GRAY)
    after_gray = cv2.cvtColor(after, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=1500)
    before_keypoints, before_features = sift.detectAndCompute(before_gray, None)
    after_keypoints, after_features = sift.detectAndCompute(after_gray, None)
    if before_features is None or after_features is None:
        return edited, 0.0, 0.0
    matches = cv2.BFMatcher().knnMatch(before_features, after_features, k=2)
    good = [first for first, second in matches if first.distance < 0.7 * second.distance]
    if len(good) < 12:
        return edited, 0.0, 0.0
    source = np.float32([before_keypoints[match.queryIdx].pt for match in good])
    target = np.float32([after_keypoints[match.trainIdx].pt for match in good])
    transform, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if transform is None:
        return edited, 0.0, 0.0
    aligned = cv2.warpAffine(edited, transform, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    inlier_ratio = float(inliers.mean())
    identity_penalty = float(np.abs(transform - np.array([[1, 0, 0], [0, 1, 0]])).mean())
    return aligned, inlier_ratio, identity_penalty


def build_pair_manifest(pair_dir: str | Path, data_root: str | Path, split: str = "train") -> Path:
    pair_dir = Path(pair_dir)
    data_root = Path(data_root).resolve()
    output_root = data_root / "web_pairs"
    output_root.mkdir(parents=True, exist_ok=True)
    records = []
    for before in sorted(pair_dir.glob("*_before.*")):
        after = before.with_name(before.name.replace("_before.", "_after."))
        if not after.is_file():
            continue
        original = read_image(before).rgb
        edited = read_image(after).rgb
        if original.shape != edited.shape:
            continue
        aligned, inlier_ratio, identity_penalty = _aligned_metrics(original, edited)
        alignment = {
            "sift_inlier_ratio": inlier_ratio,
            "transform_difference": identity_penalty,
        }
        landmark_ratio = None
        landmark_difference = None
        if inlier_ratio < 0.35:
            from .landmarks import FaceLandmarks

            model_path = data_root / "models" / "face_landmarker.task"
            if model_path.is_file():
                from .web import _registration_score

                landmark_ratio, aligned = _registration_score(original, edited, FaceLandmarks(model_path))
                alignment["landmark_inlier_ratio"] = landmark_ratio
                if landmark_ratio >= 0.5:
                    aligned, inlier_ratio, landmark_difference = _aligned_metrics(original, aligned)
                    alignment["registered_sift_inlier_ratio"] = inlier_ratio
                    alignment["registered_transform_difference"] = landmark_difference
        group_id = f"web_{before.name.removesuffix('_before' + before.suffix)}"
        source_relative = f"web_pairs/{group_id}/source.png"
        edited_relative = f"web_pairs/{group_id}/edited.png"
        (output_root / group_id).mkdir(exist_ok=True)
        Image.fromarray(original).save(data_root / source_relative)
        Image.fromarray(aligned).save(data_root / edited_relative)
        common = {
            "group_id": group_id, "split": split, "labels": [None, None, None, None],
            "dataset": "user_collected_before_after", "role": "weak_paired_retouch",
            "alignment": alignment,
        }
        source_record = {"sample_id": f"{group_id}_source", "path": source_relative, "presence": 0, **common}
        edited_record = {
            "sample_id": f"{group_id}_edited", "path": edited_relative, "pair_path": source_relative,
            "presence": 1, **common,
        }
        registered = landmark_ratio is not None and landmark_ratio >= 0.5
        if not registered and inlier_ratio < 0.35:
            continue
        source_quality = assess_record(source_record, "manifest.jsonl", data_root)
        edited_quality = assess_record(edited_record, "manifest.jsonl", data_root)
        if not source_quality["reject_reasons"] and not edited_quality["reject_reasons"]:
            records.extend([source_record, edited_record])
    return write_manifest(records, data_root / "manifests" / "web_pairs.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="Align and weakly label collected before/after pairs")
    parser.add_argument("--pair-dir", required=True, help="Directory of matching *_before.jpg and *_after.jpg files")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", choices=("train", "validation", "test"), default="train")
    args = parser.parse_args()
    print(build_pair_manifest(args.pair_dir, args.data_root, args.split))


if __name__ == "__main__":
    main()
