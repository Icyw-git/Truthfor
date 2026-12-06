from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

TASK_NAMES = ("eye_enlarge", "face_lift", "smoothing", "whitening")
VALID_SPLITS = {"train", "validation", "test"}


def normalize_labels(labels: Iterable[int | None]) -> list[int | None]:
    values = list(labels)
    if len(values) != 4:
        raise ValueError("labels must contain four retouching types")
    return [None if value is None else int(value) for value in values]


def normalize_presence_label(value: int | None) -> int | None:
    if value is not None and value not in (0, 1):
        raise ValueError("presence must be 0, 1, or null")
    return value


def presence_target(record: dict) -> int:
    explicit = normalize_presence_label(record.get("presence"))
    labels = normalize_labels(record["labels"])
    if explicit is not None:
        if all(value is not None for value in labels):
            derived = int(any(value > 0 for value in labels))
            if explicit != derived:
                raise ValueError("presence conflicts with the four operation labels")
        return explicit
    if all(value is not None for value in labels):
        return int(any(value > 0 for value in labels))
    return -1


def validate_manifest(records: list[dict]) -> None:
    identifiers: set[str] = set()
    groups: dict[str, str] = {}
    path_roles: dict[str, str] = {}
    for record in records:
        for field in ("sample_id", "path", "group_id", "split", "labels"):
            if field not in record:
                raise ValueError(f"missing field: {field}")
        if record["sample_id"] in identifiers:
            raise ValueError(f"duplicate sample_id: {record['sample_id']}")
        role = str(record.get("role", ""))
        if record["path"] in path_roles:
            if path_roles[record["path"]] != role or role != "external_test":
                raise ValueError(f"duplicate path: {record['path']}")
        else:
            path_roles[record["path"]] = role
        if record["split"] not in VALID_SPLITS:
            raise ValueError(f"invalid split: {record['split']}")
        previous = groups.setdefault(record["group_id"], record["split"])
        if previous != record["split"]:
            raise ValueError(f"group leakage: {record['group_id']}")
        for value in normalize_labels(record["labels"]):
            if value is not None and value not in (0, 1, 2, 3):
                raise ValueError(f"invalid grade: {value}")
        presence_target(record)
        identifiers.add(record["sample_id"])


def resolve_record_path(record: dict, manifest_path: str | Path, data_root: str | Path | None = None) -> Path:
    path = Path(record["path"])
    if path.is_absolute():
        return path
    if data_root is not None:
        return Path(data_root) / path
    return Path(manifest_path).resolve().parent.parent / path


def write_manifest(records: list[dict], destination: str | Path) -> Path:
    validate_manifest(records)
    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return output


def load_manifest(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    validate_manifest(records)
    return records


def prepare_faldetector(root: str | Path, output: str | Path) -> list[dict]:
    root = Path(root)
    records = []
    for folder in ("original", "modified"):
        for image_path in sorted((root / folder).glob("*.png")):
            grade = 0 if folder == "original" else 1
            records.append(
                {
                    "sample_id": f"fal_{folder}_{image_path.stem}",
                    "path": str(image_path.resolve()),
                    "group_id": f"fal_{image_path.stem}",
                    "split": "test",
                    "labels": [None, grade, None, None],
                    "dataset": "faldetector",
                    "role": "external_test",
                }
            )
    if len(records) != 2000:
        raise ValueError(f"expected 2000 FAL images, found {len(records)}")
    write_manifest(records, output)
    return records


def prepare_ffhq_negatives(
    root: str | Path,
    output: str | Path,
    exclude_group_ids: Iterable[str] = (),
    seed: int = 42,
) -> list[dict]:
    root = Path(root)
    excluded = set(exclude_group_ids)
    records = []
    for image_path in sorted(root.glob("*.png")):
        group_id = f"ffhq_{image_path.stem}"
        if group_id in excluded:
            continue
        records.append(
            {
                "sample_id": f"ffhq_negative_{image_path.stem}",
                "path": str(image_path.resolve()),
                "group_id": group_id,
                "split": grouped_hash_split(group_id, seed=seed),
                "labels": [0, 0, 0, 0],
                "presence": 0,
                "dataset": "ffhq_original",
                "role": "clean_negative",
            }
        )
    if not records:
        raise ValueError(f"no FFHQ negatives found under {root}")
    write_manifest(records, output)
    return records


def grouped_hash_split(
    group_id: str, seed: int = 42, train: float = 0.8, validation: float = 0.1
) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64)
    if value < train:
        return "train"
    if value < train + validation:
        return "validation"
    return "test"


def stratified_indices(labels: np.ndarray, counts: dict[str, int], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected: list[np.ndarray] = []
    binary = (np.asarray(labels, dtype=np.float32) > 0).astype(np.float32)
    binary[np.isnan(binary)] = 0.0
    fully_known = np.all(~np.isnan(labels), axis=1)
    for name, count in counts.items():
        if name == "clean":
            weights = (fully_known & np.all(binary == 0, axis=1)).astype(np.float32)
        elif name == "multi":
            weights = (fully_known & (binary.sum(axis=1) >= 2)).astype(np.float32)
        elif name == "single":
            weights = (fully_known & (binary.sum(axis=1) == 1)).astype(np.float32)
        else:
            task = TASK_NAMES.index(name)
            weights = binary[:, task]
        if count < 0:
            raise ValueError("stratum counts must be non-negative")
        candidates = np.flatnonzero(weights > 0)
        if candidates.size == 0 and count > 0:
            raise ValueError(f"no samples for stratum: {name}")
        if count > 0:
            selected.append(rng.choice(candidates, size=count, replace=False))
    if not selected:
        return np.empty(0, dtype=np.int64)
    indices = np.concatenate(selected)
    rng.shuffle(indices)
    return indices


def manifest_summary(records: list[dict]) -> dict:
    summary: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in records:
        summary[record["split"]]["images"] += 1
        for index, grade in enumerate(normalize_labels(record["labels"])):
            if grade is not None:
                summary[record["split"]][f"{TASK_NAMES[index]}_positive"] += int(grade > 0)
    return {split: dict(values) for split, values in summary.items()}


def make_weighted_sampler(records: list[dict], seed: int, epoch: int) -> WeightedRandomSampler | None:
    if not any("sample_weight" in record for record in records):
        return None
    if any(not isinstance(record.get("sample_weight"), (int, float)) for record in records):
        raise ValueError("all records must define a numeric sample_weight when sampling is enabled")
    weights = np.asarray([record["sample_weight"] for record in records], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("sample_weight values must be finite, non-negative, and have a positive sum")
    generator = torch.Generator().manual_seed(seed + epoch)
    return WeightedRandomSampler(weights, num_samples=len(records), replacement=True, generator=generator)

