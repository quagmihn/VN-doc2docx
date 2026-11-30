"""Normalize local annotations. Network download is a separate explicit command."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from data.dataset_loaders import DatasetError, _read, coco_records, load_records


def assign_splits(rows, seed):
    groups = sorted({str(row["group_id"]) for row in rows if row.get("group_id")})
    if len(groups) < 3 or any(not row.get("group_id") for row in rows):
        raise DatasetError("need >=3 authoritative source group IDs for automatic splitting")
    Random(seed).shuffle(groups)
    count = max(1, len(groups) // 5)
    splits = {group: ("test" if n < count else "val" if n < 2 * count else "train") for n, group in enumerate(groups)}
    for row in rows:
        row["split"] = splits[str(row["group_id"])]


def _materialize_image(value, root, output):
    if isinstance(value, dict):
        if content := value.get("bytes"):
            from PIL import Image

            key = hashlib.sha256(content).hexdigest()
            with Image.open(BytesIO(content)) as image:
                extension = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "TIFF": "tiff"}.get(image.format)
                image.verify()
            if not extension:
                raise DatasetError("unsupported embedded image format")
            output.mkdir(parents=True, exist_ok=True)
            path = output / f"{key}.{extension}"
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(content)
            return path.resolve()
        value = value.get("path")
    if not isinstance(value, str) or not value.strip():
        raise DatasetError("image must be a local path or a Parquet image struct")
    return (root / value).resolve()


def prepare(source, output, task, fields=None, image_root=None, coco=False, seed=42):
    source, output = Path(source), Path(output)
    raw = _read(source)
    fields = fields or {}
    rows = coco_records(raw, fields) if coco else [{fields.get(key, key): value for key, value in row.items()} for row in raw]
    if rows and not any(row.get("split") for row in rows):
        assign_splits(rows, seed)
    elif any(not row.get("split") for row in rows):
        raise DatasetError("provide every official split or leave all empty")
    image_root = Path(image_root) if image_root else source.parent
    for row in rows:
        for item in row["pages"] if task == "order" else [row]:
            item["image"] = str(_materialize_image(item["image"], image_root, output.parent / "images"))
            for key in ("regions", "layout"):
                if isinstance(item.get(key), str):
                    item[key] = json.loads(item[key])
            if isinstance(item.get("handwritten"), str):
                item["handwritten"] = item["handwritten"].lower() in {"1", "true", "yes"}
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, suffix=".jsonl", encoding="utf-8",
                            delete=False) as destination:
        temporary = Path(destination.name)
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            for row in rows:
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")
        load_records(temporary, task)
        output.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def extract_pages(source, output):
    """Rasterize an explicitly supplied PDF, or convert a DOCX with local LibreOffice."""
    import shutil
    import subprocess
    from tempfile import TemporaryDirectory

    import pymupdf

    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        pdf = source
        if source.suffix.lower() == ".docx":
            binary = shutil.which("soffice") or shutil.which("libreoffice")
            if binary is None:
                raise DatasetError("DOCX rasterization needs local LibreOffice")
            profile = (Path(temp) / "profile").as_uri()
            subprocess.run([binary, f"-env:UserInstallation={profile}", "--headless", "--convert-to", "pdf",
                            "--outdir", temp, str(source.resolve())], check=True, timeout=120)
            pdf = Path(temp) / (source.stem + ".pdf")
        with pymupdf.open(pdf) as doc:
            pages = []
            for index, page in enumerate(doc):
                image = output / f"page-{index + 1:04d}.png"
                if image.exists():
                    raise FileExistsError(image)
                page.get_pixmap(dpi=144).save(image)
                pages.append({"image": str(image.resolve()), "rank": index, "text": page.get_text(), "layout": [0.0] * 8})
    destination = output / "pages.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(pages, stream, ensure_ascii=False, indent=2)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    local = sub.add_parser("import")
    local.add_argument("--source", required=True)
    local.add_argument("--out", required=True)
    local.add_argument("--task", choices=("ocr", "layout", "order"), required=True)
    local.add_argument("--image-root")
    local.add_argument("--field-map", default="{}", help="JSON mapping source fields/categories to canonical names")
    local.add_argument("--coco", action="store_true")
    local.add_argument("--seed", type=int, default=42)
    pdf = sub.add_parser("pages")
    pdf.add_argument("source")
    pdf.add_argument("out")
    download = sub.add_parser("download-hf")
    download.add_argument("dataset")
    download.add_argument("--revision", required=True)
    download.add_argument("--include", action="append", required=True)
    download.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "import":
        print(prepare(args.source, args.out, args.task, json.loads(args.field_map), args.image_root, args.coco, args.seed))
    elif args.command == "pages":
        print(extract_pages(args.source, args.out))
    else:
        from huggingface_hub import snapshot_download

        print(snapshot_download(args.dataset, repo_type="dataset", revision=args.revision, local_dir=args.out,
                                allow_patterns=args.include))


if __name__ == "__main__":
    main()
