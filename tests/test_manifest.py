from __future__ import annotations

from truthfor.training.manifest import load_manifest, prepare_ffhq_negatives


def test_ffhq_negatives_exclude_ffhqr_groups_and_split_by_group(tmp_path) -> None:
    negatives = tmp_path / "negatives"
    negatives.mkdir()
    for name in ("00010", "00011", "00012"):
        (negatives / f"{name}.png").write_bytes(b"not decoded during manifest validation")
    manifest = tmp_path / "negatives.jsonl"
    prepare_ffhq_negatives(negatives, manifest, exclude_group_ids={"ffhq_00010"})
    records = load_manifest(manifest)
    assert [record["group_id"] for record in records] == ["ffhq_00011", "ffhq_00012"]
    assert all(record["labels"] == [0, 0, 0, 0] for record in records)
    assert all(record["presence"] == 0 for record in records)
    assert len({record["group_id"] for record in records}) == 2
