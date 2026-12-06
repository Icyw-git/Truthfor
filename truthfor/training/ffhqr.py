from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

import numpy as np
import requests
from PIL import Image

from .manifest import write_manifest

FFHQR_BASE_URL = "https://www.cs.ubc.ca/research/AutoRetouch"
MIRROR_ORIGINAL_BASE_URL = "https://hf-mirror.com/datasets/gaunernst/ffhq-1024-wds/resolve/main"
FFHQR_LICENSE = "CC BY-NC-SA 4.0; non-commercial research only"


def official_split(index: int) -> str:
    if 0 <= index <= 55000:
        return "train"
    if 56000 <= index <= 62000:
        return "validation"
    if 63000 <= index <= 69000:
        return "test"
    raise ValueError(f"FFHQR has no official split for index {index}; gaps are excluded")


def ffhqr_member(index: int) -> str:
    return f"ffhqr/{index - index % 1000:05d}/{index:05d}.png"


def select_indices(metadata: dict, train: int, validation: int, test: int, seed: int) -> list[int]:
    counts = {"train": train, "validation": validation, "test": test}
    selected = []
    for split, count in counts.items():
        if count < 0:
            raise ValueError("split counts must be non-negative")
        start = {"train": 0, "validation": 56000, "test": 63000}[split]
        indices = list(range(start, start + 1000))
        available = [index for index in indices if str(index) in metadata or f"{index:05d}" in metadata]
        if len(available) < count:
            raise ValueError(f"not enough metadata entries for {split}")
        selected.extend(available[:count])
    return sorted(selected)


def load_metadata(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("FFHQ metadata must be a non-empty JSON object")
    return metadata


def load_selected_metadata(path: str | Path, indices: Iterable[int]) -> dict[str, dict]:
    import ijson

    wanted = {f"{index:05d}" for index in indices}
    if not wanted:
        return {}
    selected = {}
    with Path(path).open("rb") as handle:
        for key, value in ijson.kvitems(handle, ""):
            if key in wanted:
                selected[key] = value
    if not selected:
        raise ValueError("none of the requested FFHQ indices exist in the metadata")
    return selected


def load_split_candidate_metadata(path: str | Path) -> dict[str, dict]:
    import ijson

    ranges = ((0, 1000), (56000, 57000), (63000, 64000))
    candidates = {}
    with Path(path).open("rb") as handle:
        for key, value in ijson.kvitems(handle, ""):
            try:
                index = int(key)
            except ValueError:
                continue
            if any(start <= index < stop for start, stop in ranges):
                candidates[str(index)] = value
    if not candidates:
        raise ValueError("FFHQ metadata has no entries in the pilot split ranges")
    return candidates


def download_metadata(url: str, destination: str | Path, timeout: float = 60.0) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        load_selected_metadata(destination, [0])
        return destination
    temporary = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout, headers={"Accept-Encoding": "gzip"}) as response:
        response.raise_for_status()
        with temporary.open("wb") as output:
            if response.headers.get("Content-Encoding") == "gzip":
                response.raw.decode_content = True
                with gzip.GzipFile(fileobj=response.raw) as compressed:
                    while chunk := compressed.read(1024 * 1024):
                        output.write(chunk)
            else:
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
    temporary.replace(destination)
    return destination


def _member_index(name: str) -> int | None:
    parts = PurePosixPath(name).parts
    if len(parts) != 3 or parts[0] != "ffhqr" or not parts[2].endswith(".png"):
        return None
    try:
        index = int(parts[2][:-4])
    except ValueError:
        return None
    return index if name == ffhqr_member(index) else None


def _stream_members(url: str, wanted: set[str], session: requests.Session, timeout: float):
    with session.get(url, stream=True, timeout=timeout, headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|") as archive:
            for member in archive:
                if member.name in wanted:
                    if not member.isfile():
                        raise ValueError(f"unexpected archive member: {member.name}")
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise OSError(f"cannot read archive member: {member.name}")
                    yield member.name, extracted.read()
                    wanted.remove(member.name)
                    if not wanted:
                        return


def _decode_image(data: bytes, expected_size: tuple[int, int] | None = None) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format not in ("PNG", "WEBP"):
            raise ValueError("expected a PNG or WebP image")
        if expected_size is not None and image.size != expected_size:
            raise ValueError(f"image size {image.size} does not match official {expected_size}")
        return image.convert("RGB")


def _check_original(data: bytes, specification: dict) -> None:
    if data.startswith(b"\x89PNG\r\n\x1a\n") and hashlib.md5(data).hexdigest() != specification["file_md5"]:
        raise ValueError("original image does not match the official file MD5")
    image = _decode_image(data, tuple(specification["pixel_size"]))
    digest = hashlib.md5(np.asarray(image).tobytes()).hexdigest()
    if digest != specification["pixel_md5"]:
        raise ValueError("original image does not match the official pixel MD5")


def _fetch_retouched(
    index: int,
    session: requests.Session,
    timeout: float,
    max_scan_bytes: int,
    cache_dir: str | Path | None = None,
) -> tuple[bytes, str]:
    part = index // 10000 + 1
    if cache_dir is not None:
        local_archive = Path(cache_dir) / f"ffhqr.part{part}.tar"
        if local_archive.is_file():
            return _fetch_retouched_local(local_archive, index), f"local:{local_archive}"
    url = f"{FFHQR_BASE_URL}/ffhqr.part{part}.tar"
    with session.get(url, stream=True, timeout=timeout, headers={"Accept-Encoding": "identity"}) as response:
        response.raise_for_status()
        scanned = 0
        with tarfile.open(fileobj=response.raw, mode="r|") as archive:
            for member in archive:
                scanned += member.size
                if scanned > max_scan_bytes:
                    raise ValueError(f"index {index:05d} exceeds the streaming scan limit")
                index_in_archive = _member_index(member.name)
                if index_in_archive is None:
                    continue
                if index_in_archive == index:
                    if not member.isfile():
                        raise ValueError(f"unexpected archive member: {member.name}")
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        raise OSError(f"cannot read {member.name}")
                    data = extracted.read()
                    if len(data) != member.size:
                        raise OSError(f"truncated image: {member.name}")
                    _decode_image(data, (1024, 1024))
                    return data, url
                if index_in_archive > index:
                    break
    raise ValueError(f"FFHQR image not found: {ffhqr_member(index)}")


def _fetch_retouched_local(path: Path, index: int) -> bytes:
    member_name = ffhqr_member(index)
    try:
        with tarfile.open(path, mode="r:") as archive:
            try:
                member = archive.getmember(member_name)
            except KeyError as exc:
                raise ValueError(f"local FFHQR archive has no member: {member_name}") from exc
            if not member.isfile():
                raise ValueError(f"unexpected archive member: {member_name}")
            extracted = archive.extractfile(member)
            if extracted is None:
                raise OSError(f"cannot read {member_name}")
            data = extracted.read()
    except (OSError, tarfile.TarError) as exc:
        raise ValueError(f"cannot read local FFHQR archive {path}: {exc}") from exc
    if len(data) != member.size:
        raise OSError(f"truncated image: {member_name}")
    _decode_image(data, (1024, 1024))
    return data


def _fetch_original(
    index: int,
    specification: dict,
    original_base_url: str | None,
    session: requests.Session,
    timeout: float,
) -> tuple[bytes, str, str]:
    if original_base_url is None:
        response = session.get(specification["file_url"], timeout=timeout)
        response.raise_for_status()
        return response.content, specification["file_url"], "official_google_drive"
    if original_base_url != MIRROR_ORIGINAL_BASE_URL:
        raise ValueError("only the verified WebDataset mirror layout is supported by this importer")
    shard = index - index % 1000
    url = f"{original_base_url}/{shard:05d}.tar"
    members = {f"{index:05d}.webp", f"{index:05d}.png"}
    for name, data in _stream_members(url, members, session, timeout):
        _check_original(data, specification)
        if name.endswith(".png"):
            return data, url, "mirror_original_png"
        image = _decode_image(data, tuple(specification["pixel_size"]))
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), url, "mirror_lossless_webp_reencoded_png"
    raise ValueError(f"original image {index:05d} was not found in {url}")


def _fetch_mirror_shard(
    shard: int,
    specifications: dict[int, dict],
    session: requests.Session,
    timeout: float,
) -> tuple[dict[int, tuple[bytes, str, str]], str]:
    url = f"{MIRROR_ORIGINAL_BASE_URL}/{shard:05d}.tar"
    wanted = {f"{index:05d}.webp" for index in specifications} | {f"{index:05d}.png" for index in specifications}
    results = {}
    for name, data in _stream_members(url, wanted, session, timeout):
        index = int(name[:5])
        specification = specifications[index]["image"]
        _check_original(data, specification)
        if name.endswith(".png"):
            results[index] = (data, url, "mirror_original_png")
        else:
            image = _decode_image(data, tuple(specification["pixel_size"]))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            results[index] = (buffer.getvalue(), url, "mirror_lossless_webp_reencoded_png")
    missing = sorted(set(specifications) - set(results))
    if missing:
        raise ValueError(f"original images missing from {url}: {missing}")
    return results, url


def _verified_existing(path: Path, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == expected_sha256


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


def prepare_ffhqr_pairs(
    metadata_path: str | Path,
    data_root: str | Path,
    train: int = 128,
    validation: int = 32,
    test: int = 40,
    seed: int = 42,
    original_base_url: str | None = None,
    indices: list[int] | None = None,
    timeout: float = 60.0,
    max_scan_bytes: int = 2_000_000_000,
    retouched_cache_dir: str | Path | None = None,
) -> Path:
    metadata = load_selected_metadata(metadata_path, indices) if indices is not None else load_split_candidate_metadata(metadata_path)
    metadata = {str(int(key)): value for key, value in metadata.items()}
    root = Path(data_root).resolve()
    image_root = root / "ffhqr_pairs"
    selected = select_indices(metadata, train, validation, test, seed) if indices is None else sorted(set(indices))
    if not selected:
        raise ValueError("at least one pair is required")
    if len(selected) != len(indices or selected):
        raise ValueError("duplicate FFHQR indices")
    provenance_path = root / "ffhqr_pairs.provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    else:
        provenance = {"format_version": 1, "license": FFHQR_LICENSE, "pairs": {}}
    session = requests.Session()
    session.headers["User-Agent"] = "TruthFor-FFHQR-Research-Importer/1.0"
    pending_originals = {
        index: metadata[str(index)] for index in selected if not (image_root / f"{index:05d}" / "original.png").exists()
    }
    fetched_originals: dict[int, tuple[bytes, str, str]] = {}
    if original_base_url is not None:
        if original_base_url != MIRROR_ORIGINAL_BASE_URL:
            raise ValueError("only the verified WebDataset mirror layout is supported by this importer")
        shards = sorted({index // 1000 * 1000 for index in pending_originals})
        for shard in shards:
            specifications = {index: entry for index, entry in pending_originals.items() if index // 1000 * 1000 == shard}
            images, url = _fetch_mirror_shard(shard, specifications, session, timeout)
            fetched_originals.update(images)
            print(f"verified original shard {shard:05d} from {url}", flush=True)
    for position, index in enumerate(selected, 1):
        key = f"{index:05d}"
        if str(index) not in metadata:
            raise ValueError(f"missing official metadata for {key}")
        entry = metadata[str(index)]
        split = official_split(index)
        original_path = image_root / key / "original.png"
        retouched_path = image_root / key / "retouched.png"
        existing = provenance["pairs"].get(key, {})
        if existing.get("split") not in (None, split):
            raise ValueError(f"pair {key} changed official split")
        for version, path in (("original", original_path), ("retouched", retouched_path)):
            if path.exists() and not _verified_existing(path, existing.get(version, {}).get("sha256", "")):
                raise ValueError(f"unverified or modified existing image: {path}")
        if not original_path.exists():
            if index in fetched_originals:
                data, url, encoding = fetched_originals[index]
            else:
                data, url, encoding = _fetch_original(
                    index, entry["image"], original_base_url, session, timeout
                )
            _atomic_write(original_path, data)
            existing["original"] = {
                "url": url,
                "encoding": encoding,
                "sha256": hashlib.sha256(data).hexdigest(),
                "official_file_md5": entry["image"]["file_md5"],
                "official_pixel_md5": entry["image"]["pixel_md5"],
            }
            existing["original_attribution"] = entry["metadata"]
        if not retouched_path.exists():
            data, url = _fetch_retouched(index, session, timeout, max_scan_bytes, retouched_cache_dir)
            _atomic_write(retouched_path, data)
            existing["retouched"] = {
                "url": url,
                "member": ffhqr_member(index),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        existing["split"] = split
        provenance["pairs"][key] = existing
        _atomic_write(provenance_path, json.dumps(provenance, ensure_ascii=False, indent=2).encode())
        print(f"[{position}/{len(selected)}] verified FFHQ/FFHQR pair {key}", flush=True)

    records = []
    for index in selected:
        key = f"{index:05d}"
        split = official_split(index)
        for version, presence in (("original", 0), ("retouched", 1)):
            records.append(
                {
                    "sample_id": f"ffhqr_{key}_{version}",
                    "path": str(Path("ffhqr_pairs") / key / f"{version}.png"),
                    "group_id": f"ffhq_{key}",
                    "split": split,
                    "labels": [None, None, None, None],
                    "presence": presence,
                    "dataset": "ffhqr",
                    "role": "paired_general_retouch",
                    "pair_path": str(Path("ffhqr_pairs") / key / ("retouched.png" if version == "original" else "original.png")),
                }
            )
    manifest = write_manifest(records, root / "manifests" / "ffhqr_pairs.jsonl")
    summary = {
        "dataset": "FFHQ + FFHQR",
        "license": FFHQR_LICENSE,
        "pairs": len(selected),
        "images": len(records),
        "scope": "general professional retouching only; four operation labels are unknown",
        "original_base_url": original_base_url or "official per-image URLs from FFHQ metadata",
        "retouched_base_url": FFHQR_BASE_URL,
        "indices": selected,
    }
    _atomic_write(
        root / "ffhqr_pairs.summary.json", json.dumps(summary, ensure_ascii=False, indent=2).encode()
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify a small official FFHQ/FFHQR paired subset")
    parser.add_argument("--metadata", default="data/ffhq_meta/ffhq-dataset-v1.json")
    parser.add_argument("--metadata-url", help="download metadata when --metadata is absent")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--train", type=int, default=128)
    parser.add_argument("--validation", type=int, default=32)
    parser.add_argument("--test", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--original-base-url", help="explicitly opt into a verified mirror; default uses official URLs")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--max-scan-bytes", type=int, default=2_000_000_000)
    parser.add_argument("--retouched-cache-dir", help="directory containing ffhqr.partN.tar archives")
    parser.add_argument("--indices", type=lambda value: [int(item) for item in value.split(",") if item])
    args = parser.parse_args()
    if args.metadata_url and not Path(args.metadata).is_file():
        download_metadata(args.metadata_url, args.metadata, timeout=args.timeout)
    manifest = prepare_ffhqr_pairs(
        args.metadata,
        args.data_root,
        args.train,
        args.validation,
        args.test,
        args.seed,
        args.original_base_url,
        indices=args.indices,
        timeout=args.timeout,
        max_scan_bytes=args.max_scan_bytes,
        retouched_cache_dir=args.retouched_cache_dir,
    )
    print(manifest)


if __name__ == "__main__":
    main()
