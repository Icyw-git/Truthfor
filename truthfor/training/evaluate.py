from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from truthfor.analyze import analyze_image

from .manifest import load_manifest


def evaluate_classical_external_test(
    manifest_path: str | Path,
    output_path: str | Path,
    threshold: float = 0.62,
    limit_per_class: int = 0,
) -> dict:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    records = load_manifest(manifest_path)
    if not records or any(record.get("role") != "external_test" for record in records):
        raise ValueError("classical external evaluation requires external_test records only")
    labels = []
    selected = []
    for record in records:
        normalized = record["labels"]
        known = [(index, value) for index, value in enumerate(normalized) if value is not None]
        if len(known) != 1 or known[0][0] != 1:
            raise ValueError("classical external evaluation currently supports only face_lift labels")
        label = int(known[0][1] > 0)
        if limit_per_class > 0 and labels.count(label) >= limit_per_class:
            continue
        selected.append(record)
        labels.append(label)

    predictions = []
    per_sample = []
    started = time.perf_counter()
    for record, label in zip(selected, labels, strict=True):
        report = analyze_image(record["path"])
        predictions.append(report.probability)
        per_sample.append(
            {
                "sample_id": record["sample_id"],
                "label": label,
                "probability": report.probability,
                "predicted_positive": bool(report.probability >= threshold),
            }
        )
    labels_array = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(predictions, dtype=np.float64)
    modified = labels_array == 1
    clean = labels_array == 0
    result = {
        "dataset": "faldetector",
        "model": "uncalibrated_classical_evidence_fusion",
        "threshold": threshold,
        "scope": "external face-warping only; not comprehensive beauty detection accuracy",
        "samples": len(selected),
        "modified_samples": int(modified.sum()),
        "clean_samples": int(clean.sum()),
        "modified_detection_rate": float((probabilities[modified] >= threshold).mean()),
        "clean_false_positive_rate": float((probabilities[clean] >= threshold).mean()),
        "balanced_accuracy_at_threshold": float(
            ((probabilities[modified] >= threshold).mean() + (probabilities[clean] < threshold).mean()) / 2
        ),
        "face_lift_average_precision": float(average_precision_score(labels_array, probabilities)),
        "face_lift_roc_auc": float(roc_auc_score(labels_array, probabilities)),
        "seconds": time.perf_counter() - started,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    output.with_suffix(".samples.json").write_text(
        json.dumps(per_sample, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the old detector on the held-out FAL face-warping set")
    parser.add_argument("--manifest", default="data/manifests/faldetector_test.jsonl")
    parser.add_argument("--output", default="outputs/fal_classical_baseline.json")
    parser.add_argument("--threshold", type=float, default=0.62)
    parser.add_argument("--limit-per-class", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(evaluate_classical_external_test(args.manifest, args.output, args.threshold, args.limit_per_class), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
