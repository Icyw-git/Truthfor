from __future__ import annotations

import hashlib
import io
import json
import tarfile

import numpy as np
import pytest
from PIL import Image

from truthfor.training.ffhqr import (
    _fetch_retouched,
    _member_index,
    ffhqr_member,
    official_split,
    prepare_ffhqr_pairs,
)
from truthfor.training.manifest import load_manifest


def _png(seed: int) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def _entry(data: bytes) -> dict:
    return {
        "file_size": len(data),
        "file_md5": hashlib.md5(data).hexdigest(),
        "pixel_size": [1024, 1024],
        "pixel_md5": hashlib.md5(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).tobytes()).hexdigest(),
    }


def _metadata(indices: list[int]) -> dict:
    return {
        f"{index:05d}": {
            "image": {**_entry(_png(index)), "file_url": f"https://official.invalid/{index}.png"},
            "metadata": {"license": "test-license", "photo_url": "https://official.invalid/photo"},
        }
        for index in indices
    }


class _Response:
    def __init__(self, data: bytes):
        self.raw = io.BytesIO(data)
        self.content = data

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def raise_for_status(self):
        return None


class _Session:
    def __init__(self, originals: dict[str, bytes], archives: dict[str, bytes]):
        self.originals = originals
        self.archives = archives
        self.headers = {}

    def get(self, url: str, **kwargs):
        if url in self.originals:
            return _Response(self.originals[url])
        return _Response(self.archives[url])


def test_official_split_and_safe_member_names() -> None:
    assert official_split(0) == "train"
    assert official_split(56000) == "validation"
    assert official_split(69000) == "test"
    with pytest.raises(ValueError, match="gaps"):
        official_split(55001)
    assert _member_index(ffhqr_member(765)) == 765
    assert _member_index("ffhqr/../../00000.png") is None
    assert _member_index("ffhqr/00000/evil.png") is None


def test_prepare_pairs_from_official_sources(tmp_path, monkeypatch) -> None:
    indices = [765, 56000, 63000]
    metadata = _metadata(indices)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    originals = {entry["image"]["file_url"]: _png(int(index)) for index, entry in metadata.items()}
    archives = {}
    for index in indices:
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            data = _png(index + 1)
            info = tarfile.TarInfo(ffhqr_member(index))
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        archives[f"https://www.cs.ubc.ca/research/AutoRetouch/ffhqr.part{index // 10000 + 1}.tar"] = buffer.getvalue()
    session = _Session(originals, archives)
    monkeypatch.setattr("truthfor.training.ffhqr.requests.Session", lambda: session)
    manifest = prepare_ffhqr_pairs(metadata_path, tmp_path / "data", indices=indices)
    records = load_manifest(manifest)
    assert len(records) == 6
    assert {record["presence"] for record in records} == {0, 1}
    assert all(record["labels"] == [None] * 4 for record in records)
    assert {record["split"] for record in records} == {"train", "validation", "test"}
    provenance = json.loads((tmp_path / "data" / "ffhqr_pairs.provenance.json").read_text(encoding="utf-8"))
    assert provenance["pairs"]["00765"]["original_attribution"]["license"] == "test-license"

    prepare_ffhqr_pairs(metadata_path, tmp_path / "data", indices=indices)
    original = tmp_path / "data" / "ffhqr_pairs" / "00765" / "original.png"
    original.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="unverified"):
        prepare_ffhqr_pairs(metadata_path, tmp_path / "data", indices=indices)


def test_retouched_download_rejects_truncated_images() -> None:
    with pytest.raises(tarfile.ReadError):
        _fetch_retouched(765, _Session({}, {"https://www.cs.ubc.ca/research/AutoRetouch/ffhqr.part1.tar": b"bad"}), 1, 1000)


def test_retouched_reads_local_archive(tmp_path) -> None:
    data = _png(765)
    archive_path = tmp_path / "ffhqr.part1.tar"
    with tarfile.open(archive_path, mode="w") as archive:
        info = tarfile.TarInfo(ffhqr_member(765))
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))

    fetched, source = _fetch_retouched(765, _Session({}, {}), 1, 1000, cache_dir=tmp_path)
    assert fetched == data
    assert source == f"local:{archive_path}"

    with pytest.raises(ValueError, match="has no member"):
        _fetch_retouched(766, _Session({}, {}), 1, 1000, cache_dir=tmp_path)
