from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..imageio import read_image
from ..training.manifest import grouped_hash_split, write_manifest
from ..training.quality import assess_record
from .landmarks import MODEL_URL, FaceLandmarks
from .operators import OPERATOR_VERSION, OPERATORS


def _recipe(rng: np.random.Generator, index: int) -> list[int]:
    labels = [0, 0, 0, 0]
    if index < 4:
        labels[index] = 1
    elif index < 8:
        labels[index - 4] = 2
    elif index < 12:
        labels[index - 8] = 3
    elif index == 12:
        pass
    else:
        for task in rng.permutation(4)[: int(rng.integers(1, 5))]:
            labels[task] = int(rng.integers(1, 4))
        if not any(labels):
            labels[index % 4] = int(rng.integers(1, 4))
    return labels


def build_dataset(
    source_dir: str | Path,
    data_root: str | Path,
    model_path: str | Path,
    limit: int = 0,
    variants: int = 8,
    seed: int = 42,
) -> Path:
    if variants < 4:
        raise ValueError("variants must be at least four; use at least 13 for single-operation grade coverage")
    source_dir = Path(source_dir)
    data_root = Path(data_root).resolve()
    output_root = data_root / "synthetic_retouch"
    output_root.mkdir(parents=True, exist_ok=True)
    sources = sorted(path for path in source_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if limit:
        sources = sources[:limit]
    if not sources:
        raise ValueError(f"no source images in {source_dir}")
    detector = FaceLandmarks(model_path)
    records = []
    rejected = []
    provenance = {"operator_version": OPERATOR_VERSION, "landmark_model": MODEL_URL, "seed": seed, "images": []}
    for index, source_path in enumerate(sources):
        bundle = read_image(source_path)
        image = bundle.rgb
        landmarks = detector.detect(image)
        group_id = f"selfbuilt_{source_path.stem}"
        if landmarks is None:
            provenance["images"].append({"source": str(source_path), "status": "no_single_face"})
            continue
        split = grouped_hash_split(group_id, seed=seed)
        relative_source = f"synthetic_retouch/{source_path.stem}/source.png"
        source_output = data_root / relative_source
        source_output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(source_output)
        records.append({
            "sample_id": f"{group_id}_source", "path": relative_source, "group_id": group_id,
            "split": split, "labels": [0, 0, 0, 0], "presence": 0,
            "dataset": "selfbuilt_landmark_retouch", "role": "selfbuilt_source",
        })
        rng = np.random.default_rng([seed, index])
        for variant in range(variants):
            labels = _recipe(rng, variant)
            edited = image.copy()
            parameters = {}
            for task, (name, operator) in enumerate(OPERATORS.items()):
                strength = labels[task]
                if strength:
                    edited = operator(edited, landmarks, strength)
                    parameters[name] = strength
            relative = f"synthetic_retouch/{source_path.stem}/edit_{variant:02d}.png"
            Image.fromarray(edited).save(data_root / relative)
            record = {
                "sample_id": f"{group_id}_edit_{variant:02d}", "path": relative,
                "pair_path": relative_source, "group_id": group_id, "split": split,
                "labels": labels, "presence": int(any(labels)), "dataset": "selfbuilt_landmark_retouch",
                "role": "selfbuilt_edit", "generation": {"version": OPERATOR_VERSION, "parameters": parameters},
            }
            quality = assess_record(record, "manifest.jsonl", data_root)
            if not quality["reject_reasons"]:
                record["quality"] = quality
                records.append(record)
            else:
                record["quality"] = quality
                rejected.append(record)
        provenance["images"].append({
            "source": str(source_path), "source_sha256": hashlib.sha256(bundle.raw).hexdigest(), "split": split,
        })
        print(f"[{index + 1}/{len(sources)}] {source_path.name}: generated", flush=True)
    manifest = write_manifest(records, data_root / "manifests" / "selfbuilt.jsonl")
    if rejected:
        write_manifest(rejected, data_root / "manifests" / "selfbuilt_rejected.jsonl")
    provenance["samples"] = len(records)
    (output_root / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate graded, paired retouching labels from source portraits")
    parser.add_argument("--source-dir", default="data/ffhq_negatives")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--model", default="data/models/face_landmarker.task")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--variants", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = Path(args.model)
    if not model.is_file():
        import requests

        model.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(MODEL_URL, timeout=120)
        response.raise_for_status()
        model.write_bytes(response.content)
    print(build_dataset(args.source_dir, args.data_root, model, args.limit, args.variants, args.seed))


if __name__ == "__main__":
    main()
