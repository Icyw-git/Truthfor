from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image

from .manifest import write_manifest

MIRRORPPR_BASE_URL = "https://hf-mirror.com/datasets/SJTU-DENG-Lab/MirrorPPR47M/resolve/main"
FACE_METADATA_URL = f"{MIRRORPPR_BASE_URL}/professional/metadata/single_ops_face.json"
EYE_OPERATIONS = {"eye_height_left+eye_height_right", "eye_width_left+eye_width_right"}
FACE_OPERATIONS = {"face_trans", "jaw_trans", "mandible_left+mandible_right", "temple_left+temple_right"}


def load_records(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as handle:
        records = json.load(handle)
    required = {"image_id", "operation_id", "source_tile_path", "edited_tile_path"}
    if not isinstance(records, list) or not records or any(not required <= record.keys() for record in records):
        raise ValueError("invalid MirrorPPR professional metadata")
    return records


def download_file(url: str, destination: Path, session: requests.Session, timeout: float = 60.0) -> bytes:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        try:
            with Image.open(destination) as image:
                image.verify()
            return destination.read_bytes()
        except OSError:
            pass
    with session.get(url, timeout=timeout) as response:
        response.raise_for_status()
        data = response.content
    temporary = destination.with_name(destination.name + ".part")
    temporary.write_bytes(data)
    try:
        with Image.open(temporary) as image:
            image.verify()
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"invalid MirrorPPR image: {url}") from error
    temporary.replace(destination)
    return data


def prepare_mirrorppr(
    metadata_path: str | Path,
    data_root: str | Path,
    source_limit: int = 32,
    operation_scope: str = "eye",
    endpoint: str = MIRRORPPR_BASE_URL,
    timeout: float = 60.0,
    metadata_url: str = FACE_METADATA_URL,
) -> Path:
    if source_limit <= 0:
        raise ValueError("source_limit must be positive")
    if operation_scope not in {"eye", "geometry"}:
        raise ValueError("operation_scope must be eye or geometry")
    metadata_path = Path(metadata_path)
    if not metadata_path.is_file():
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(metadata_url, timeout=timeout) as response:
            response.raise_for_status()
            metadata_path.write_bytes(response.content)
    metadata = load_records(metadata_path)
    by_image: dict[str, list[dict]] = defaultdict(list)
    sources: dict[str, str] = {}
    for record in metadata:
        operation, _, direction = record["operation_id"].rpartition(":")
        if direction != "100":
            continue
        if operation_scope == "eye" and operation not in EYE_OPERATIONS:
            continue
        by_image[record["image_id"]].append(record)
        sources[record["image_id"]] = record["source_tile_path"]
    selected = dict(list(by_image.items())[:source_limit])
    if not selected:
        raise ValueError("no MirrorPPR samples match the requested operations")
    data_root = Path(data_root).resolve()
    output_root = data_root / "mirrorppr_pairs"
    output_root.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "TruthFor-MirrorPPR-Research-Importer/1.0"
    provenance = {"source": MIRRORPPR_BASE_URL, "scope": operation_scope, "images": {}}
    records = []
    for position, (image_id, operations) in enumerate(selected.items(), 1):
        safe_id = image_id.replace(":", "_")
        split = "train" if position % 10 < 8 else "validation" if position % 10 == 8 else "test"
        source_relative = f"mirrorppr_pairs/{safe_id}/source.png"
        source_data = download_file(
            f"{endpoint}/{sources[image_id]}", data_root / source_relative, session, timeout
        )
        labels = [0, None, None, None] if operation_scope == "eye" else [None, None, None, None]
        records.append({
            "sample_id": f"mirrorppr_{safe_id}_source",
            "path": source_relative,
            "group_id": f"mirrorppr_{safe_id}",
            "split": split,
            "labels": labels,
            "presence": None,
            "dataset": "mirrorppr47m_professional",
            "role": "paired_eye_geometry" if operation_scope == "eye" else "paired_geometry",
        })
        provenance["images"][image_id] = {"source_sha256": hashlib.sha256(source_data).hexdigest(), "operations": []}
        for operation in operations:
            edited_relative = f"mirrorppr_pairs/{safe_id}/{operation['operation_id'].replace(':', '_')}.png"
            edited_data = download_file(
                f"{endpoint}/{operation['edited_tile_path']}", data_root / edited_relative, session, timeout
            )
            operation_name = operation["operation_id"].rsplit(":", 1)[0]
            eye_label = 1 if operation_name in EYE_OPERATIONS else None
            face_label = 1 if operation_scope == "geometry" and operation_name in FACE_OPERATIONS else None
            if operation_scope == "eye":
                labels = [eye_label, None, None, None]
            else:
                labels = [eye_label, face_label, None, None]
            records.append({
                "sample_id": f"mirrorppr_{safe_id}_{operation['operation_id'].replace(':', '_')}",
                "path": edited_relative,
                "group_id": f"mirrorppr_{safe_id}",
                "split": split,
                "labels": labels,
                "presence": None,
                "dataset": "mirrorppr47m_professional",
                "role": "paired_eye_geometry" if operation_scope == "eye" else "paired_geometry",
                "pair_path": source_relative,
                "operation": operation["operation_id"],
            })
            provenance["images"][image_id]["operations"].append({
                "operation_id": operation["operation_id"],
                "sha256": hashlib.sha256(edited_data).hexdigest(),
            })
        print(f"[{position}/{len(selected)}] prepared MirrorPPR {image_id}", flush=True)
    manifest = write_manifest(records, data_root / "manifests" / f"mirrorppr_{operation_scope}.jsonl")
    provenance["samples"] = len(records)
    (output_root / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a grouped MirrorPPR professional paired subset")
    parser.add_argument("--metadata", default="data/MirrorPPR47M/professional/metadata/single_ops_face.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--source-limit", type=int, default=32)
    parser.add_argument("--operation-scope", choices=("eye", "geometry"), default="eye")
    parser.add_argument("--endpoint", default=MIRRORPPR_BASE_URL)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--metadata-url", default=FACE_METADATA_URL)
    args = parser.parse_args()
    print(prepare_mirrorppr(args.metadata, args.data_root, args.source_limit, args.operation_scope, args.endpoint, args.timeout, args.metadata_url))


if __name__ == "__main__":
    main()
