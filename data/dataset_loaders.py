"""Adapters to task JSONL manifests. All geometry in manifest image pixels."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import unicodedata


class DatasetError(ValueError):
    pass


def _read(path):
    if not path.is_file():
        raise DatasetError(f"dataset manifest missing: {path}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    with path.open(encoding="utf-8") as stream:
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in stream if line.strip()]
        return json.load(stream)


def coco_records(source, categories):
    names = {item["id"]: item["name"] for item in source["categories"]}
    regions = defaultdict(list)
    for annotation in source["annotations"]:
        x, y, w, h = annotation["bbox"]
        label = names[annotation["category_id"]]
        regions[annotation["image_id"]].append({"label": categories.get(label, label), "bbox": [x, y, x + w, y + h]})
    rows = []
    for image in source["images"]:
        group = image.get("group_id") or image.get("doc_name") or image.get("document_id")
        if not group:
            raise DatasetError("COCO images must supply group_id/doc_name/document_id for a safe split")
        row = {"image": image["file_name"], "group_id": str(group), "regions": regions[image["id"]]}
        if image.get("split"):
            row["split"] = image["split"]
        rows.append(row)
    return rows


def load_records(path, task, split=None):
    path = Path(path)
    rows = _read(path)
    if not isinstance(rows, list) or not rows:
        raise DatasetError(f"expected a nonempty record list in {path}")
    seen_groups = {}
    by_path, by_digest = {}, {}
    for index, row in enumerate(rows, start=1):
        try:
            group = str(row["group_id"])
            partition = row["split"]
            if row["group_id"] is None or not group.strip() or partition not in {"train", "val", "test"}:
                raise DatasetError("invalid source group or split")
            if group in seen_groups and seen_groups[group] != partition:
                raise DatasetError(f"source group {group} crosses splits")
            seen_groups[group] = partition
            examples = row["pages"] if task == "order" else [row]
            if task == "order":
                ranks = [example["rank"] for example in examples]
                if not examples or any(type(rank) is not int or rank < 0 for rank in ranks) or len(set(ranks)) != len(ranks):
                    raise DatasetError("page ranks must be distinct nonnegative integers")
            for example in examples:
                image = Path(example["image"])
                file = (path.parent / image).resolve()
                if not file.is_file():
                    raise DatasetError(f"image missing: {file}")
                example["image"] = str(file)
                if file not in by_path:
                    with file.open("rb") as stream:
                        by_path[file] = hashlib.file_digest(stream, "sha256").hexdigest()
                digest = by_path[file]
                if digest in by_digest and by_digest[digest] != partition:
                    raise DatasetError("identical image content crosses dataset splits")
                by_digest[digest] = partition
                if task in {"ocr", "order"}:
                    example["text"] = unicodedata.normalize("NFC", example["text"])
                if task == "layout":
                    for region in example["regions"]:
                        x1, y1, x2, y2 = region["bbox"]
                        if not (0 <= x1 < x2 and 0 <= y1 < y2):
                            raise DatasetError("invalid region geometry")
        except (TypeError, ValueError, KeyError) as exc:
            raise DatasetError(f"{path}:{index}: {exc}") from exc
    selected = [row for row in rows if split is None or row["split"] == split]
    if not selected:
        raise DatasetError(f"no {split} samples in {path}")
    return selected
