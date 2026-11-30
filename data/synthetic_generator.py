"""Generate original Vietnamese fixtures with explicitly synthetic labels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from data.augmentation import augment
from data.preprocessing import find_font


TITLES = ("Báo cáo Tiếng Việt", "Thông báo Tiếng Việt", "Đề cương Tiếng Việt", "Bài nghiên cứu Tiếng Việt")
BODY = ("Điều 1. Phạm vi nghiên cứu", "Chất lượng tài liệu được đánh giá.",
        "Độ chính xác và khả năng đọc", "Kết quả tổng hợp cho từng nhóm.")


def _json(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def generate(root, documents=6, seed=42, pages=2, font=None, effect=None):
    if documents < 3 or pages < 2:
        raise ValueError("need at least three documents and two pages per document")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    font_path = find_font(font)
    regular = ImageFont.truetype(font_path, 18)
    title_font = ImageFont.truetype(font_path, 24)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(documents).tolist()
    holdout = max(1, documents // 5)
    groups = {index: ("val" if rank < holdout else "test" if rank < 2 * holdout else "train")
              for rank, index in enumerate(shuffled)}
    ocr, layout, order = [], [], []
    demo = {}
    for doc in range(documents):
        doc_key = f"doc-{doc:03d}"
        (root / doc_key).mkdir(exist_ok=True)
        metadata = {"group_id": doc_key, "split": groups[doc], "synthetic": True}
        entries = []
        for index in range(pages):
            # Source groups vary paper tint while pages within one source share it.
            stock = tuple(255 - ((doc // (16 ** channel)) % 16) for channel in range(3))
            image = Image.new("RGB", (600, 800), stock)
            draw = ImageDraw.Draw(image)
            regions = []

            def text(label, content, x, y, ink=regular, parent=-1):
                draw.text((x, y), content, font=ink, fill="black")
                left, top, right, bottom = draw.textbbox((x, y), content, font=ink)
                box = [max(0, left - 3), max(0, top - 3), min(image.width, right + 4), min(image.height, bottom + 4)]
                regions.append({"label": label, "bbox": box, "text": content, "parent": parent,
                                "styles": [ink is title_font, False, False], "font_size": 18 if ink is title_font else 13})

            text("title", f"{TITLES[doc % len(TITLES)]} {doc + 1}", 44, 48, title_font)
            text("text_line", BODY[(doc + index * 2) % len(BODY)], 44, 100)
            text("text_line", BODY[(doc + index * 2 + 1) % len(BODY)], 44, 134)
            if doc % 2:
                text("text_line", "Cột trái", 44, 190)
                text("text_line", "Cột phải", 320, 190)
            top = 260
            draw.rectangle((44, top, 556, top + 96), outline="black", width=2)
            draw.line((44, top + 48, 556, top + 48), fill="black", width=2)
            draw.line((300, top + 48, 300, top + 96), fill="black", width=2)
            parent = len(regions)
            cells = [
                {"row": 0, "column": 0, "column_span": 2, "text": "Nội dung", "bbox": [44, top, 556, top + 48]},
                {"row": 1, "column": 0, "text": "Số lượng", "bbox": [44, top + 48, 300, top + 96]},
                {"row": 1, "column": 1, "text": str(10 + doc + index), "bbox": [300, top + 48, 556, top + 96]},
            ]
            regions.append({"label": "table", "bbox": [44, top, 556, top + 96], "cells": cells, "parent": -1})
            for cell in cells:
                x1, y1, x2, y2 = cell["bbox"]
                cell_index = len(regions)
                regions.append({"label": "table_cell", "bbox": cell["bbox"], "parent": parent})
                text("text_line", cell["text"], x1 + 12, y1 + 10, parent=cell_index)
            text("page_number", f"{index + 1}", 287, 744)
            if effect:
                image, boxes = augment(image, [region["bbox"] for region in regions], seed + doc * pages + index, effect)
                if any(box is None for box in boxes):
                    raise ValueError("augmentation removed a synthetic region")
                for region, box in zip(regions, boxes, strict=True):
                    region["bbox"] = box
                for offset, cell in enumerate(cells):
                    cell["bbox"] = boxes[parent + 1 + 2 * offset]
            name = f"{doc_key}/page-{index + 1}.png"
            image.save(root / name)
            ordered = [region for region in regions if region["parent"] == -1]
            layout.append({"image": name, "regions": regions, **metadata})
            entries.append({"image": name, "text": "\n".join(r["text"] for r in ordered if "text" in r),
                            "layout": [len(regions) / 20, .5, .5, .8, .15, 0, 0, 0], "rank": index})
            demo[name] = {"regions": ordered, "rank": index, "document": doc_key, "columns": 1}
            for i, region in enumerate(regions):
                if "text" not in region:
                    continue
                crop = f"{doc_key}/line-{index + 1}-{i}.png"
                image.crop(region["bbox"]).save(root / crop)
                ocr.append({"image": crop, "text": region["text"], "handwritten": False, **metadata})
        order.append({"pages": [entries[i] for i in rng.permutation(len(entries))], **metadata})
    for task, rows in (("ocr", ocr), ("layout", layout), ("order", order)):
        _json(root / f"{task}.jsonl", rows)
    (root / "demo.json").write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/synthetic"))
    parser.add_argument("--documents", type=int, default=6)
    parser.add_argument("--pages", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font")
    parser.add_argument("--effect", choices=("mixed", "rotation", "perspective", "illumination", "fade", "noise", "blur", "jpeg"))
    args = parser.parse_args()
    print(generate(args.out, args.documents, args.seed, args.pages, args.font, args.effect))


if __name__ == "__main__":
    main()
