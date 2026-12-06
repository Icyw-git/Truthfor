from __future__ import annotations

import json

import numpy as np
from PIL import Image

from truthfor.training.quality import assess_dataset


def _record(name: str, pair: str | None = None) -> dict:
    return {
        "sample_id": name.removesuffix(".png"),
        "path": f"images/{name}",
        "pair_path": f"images/{pair}" if pair else None,
        "group_id": "one_source",
        "split": "train",
        "labels": [0, None, None, None],
    }


def _write_manifest(records: list[dict], path) -> None:
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")


def test_quality_accepts_valid_pair_and_rejects_misalignment(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    changed = source.copy()
    changed[80:160, 80:160] = np.clip(changed[80:160, 80:160].astype(int) + 25, 0, 255)
    Image.fromarray(source).save(images / "source.png")
    Image.fromarray(changed).save(images / "edited.png")
    Image.fromarray(np.roll(source, 80, axis=1)).save(images / "misaligned.png")
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest([
        _record("edited.png", "source.png"),
        _record("misaligned.png", "source.png"),
    ], manifest)
    summary = assess_dataset(manifest, tmp_path)
    assert summary["accepted"] == 1
    assert summary["rejected"] == 1
    assert "pair_misaligned" in summary["reject_reasons"]


def test_quality_rejects_blank_image_without_crashing(tmp_path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8)).save(images / "blank.png")
    manifest = tmp_path / "manifest.jsonl"
    _write_manifest([_record("blank.png")], manifest)
    summary = assess_dataset(manifest, tmp_path)
    assert summary["rejected"] == 1
    assert "blur_or_flat" in summary["reject_reasons"]
