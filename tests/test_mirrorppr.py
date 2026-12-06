from __future__ import annotations

import io
import json
from unittest.mock import patch

from PIL import Image

from truthfor.training.manifest import load_manifest
from truthfor.training.mirrorppr import prepare_mirrorppr
from truthfor.training.preflight import inspect_dataset


def test_prepare_mirrorppr_groups_operations_and_maps_only_eyes(tmp_path) -> None:
    metadata = [
        {"image_id": "1:0", "operation_id": operation, "source_tile_path": "source/1.png", "edited_tile_path": f"edited/{operation}.png"}
        for operation in ["eye_width_left+eye_width_right:100", "eye_width_left+eye_width_right:-100", "high_mouth:100"]
    ]
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    data = io.BytesIO()
    Image.new("RGB", (32, 32)).save(data, format="PNG")

    def save_image(url, destination, session, timeout):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data.getvalue())
        return data.getvalue()

    with patch("truthfor.training.mirrorppr.download_file", side_effect=save_image):
        manifest = prepare_mirrorppr(metadata_path, tmp_path / "data", source_limit=1, endpoint="mock://mirror")
    records = load_manifest(manifest)
    assert len(records) == 2
    assert len({record["group_id"] for record in records}) == 1
    assert {record["labels"][0] for record in records} == {0, 1}
    assert {record["split"] for record in records} == {"train"}
    assert all(record["labels"][1] is None for record in records)
    summary = inspect_dataset(records, manifest, tmp_path / "data", image_checks=2)
    assert summary["images"] == 2


def test_geometry_scope_does_not_create_false_eye_labels(tmp_path) -> None:
    metadata = [{"image_id": "1:0", "operation_id": "jaw_trans:100", "source_tile_path": "source/1.png", "edited_tile_path": "edited/jaw.png"}]
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with patch("truthfor.training.mirrorppr.download_file", side_effect=lambda url, destination, session, timeout: b"image"):
        manifest = prepare_mirrorppr(metadata_path, tmp_path / "data", source_limit=1, operation_scope="geometry", endpoint="mock://mirror")
    records = load_manifest(manifest)
    assert records[0]["labels"] == [None, None, None, None]
    assert records[1]["labels"] == [None, 1, None, None]
