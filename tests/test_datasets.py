import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data.dataset_loaders import DatasetError, load_records
from data.prepare_datasets import prepare


def test_parquet_embedded_images_and_cross_split_dedup(tmp_path):
    from io import BytesIO

    from PIL import Image

    def data(color):
        output = BytesIO()
        Image.new("RGB", (3, 3), color).save(output, format="PNG")
        return output.getvalue()

    source = tmp_path / "dataset.parquet"
    rows = [{"image": {"bytes": data(color), "path": f"{color}.png"}, "text": "Tiếng Việt",
             "group_id": str(i), "split": split} for i, (color, split) in enumerate(
                 [("red", "train"), ("blue", "val"), ("green", "test")])]
    pq.write_table(pa.Table.from_pylist(rows), source)
    result = tmp_path / "prepared" / "ocr.jsonl"
    prepare(source, result, "ocr")
    assert len(load_records(result, "ocr")) == 3
    rows[-1]["image"] = rows[0]["image"]
    pq.write_table(pa.Table.from_pylist(rows), source)
    invalid = result.with_name("invalid.jsonl")
    with pytest.raises(DatasetError, match="content.*splits"):
        prepare(source, invalid, "ocr")
    assert not invalid.exists()


def test_split_conflict_manifests(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"placeholder")
    rows = [{"image": image.name, "text": str(i), "group_id": "same", "split": split}
            for i, split in enumerate(("train", "test"))]
    path = tmp_path / "ocr.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(DatasetError, match="crosses splits"):
        load_records(path, "ocr")


def test_direct_manifest_rejects_same_bytes_under_different_names(tmp_path):
    (tmp_path / "same-a.png").write_bytes(b"identical")
    (tmp_path / "same-b.png").write_bytes(b"identical")
    path = tmp_path / "ocr.jsonl"
    rows = [{"image": f"same-{suffix}.png", "text": "Vietnamese", "group_id": suffix, "split": split}
            for suffix, split in [("a", "train"), ("b", "test")]]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(DatasetError, match="content.*splits"):
        load_records(path, "ocr", "test")
