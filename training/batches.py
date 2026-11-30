"""Construct model inputs, keeping label and identity fields out of model features."""
from functools import partial

import torch
from torch.utils.data import DataLoader

from data.dataset_loaders import load_records
from data.preprocessing import line_tensor, load_image, page_tensor


def ocr_batch(rows, max_width=768):
    images = [line_tensor(load_image(row["image"]), max_width) for row in rows]
    widths = torch.tensor([image.shape[-1] for image in images])
    batch = torch.ones((len(rows), 3, 32, int(widths.max())))
    for output, image in zip(batch, images, strict=True):
        output[..., :image.shape[-1]] = image
    return {"images": batch, "widths": widths, "texts": [row.get("text", "") for row in rows],
            "handwritten": [row.get("handwritten", False) for row in rows]}


def layout_batch(rows, size):
    from models.model2_layout import LAYOUT_CLASSES

    images, targets = [], []
    for row in rows:
        image = load_image(row["image"])
        images.append(page_tensor(image, size))
        regions = row.get("regions", [])
        boxes = torch.tensor([region["bbox"] for region in regions], dtype=torch.float32).reshape(-1, 4)
        boxes /= torch.tensor([image.width, image.height, image.width, image.height])
        if ((boxes < 0) | (boxes > 1)).any():
            raise ValueError(f"annotation exceeds image dimensions: {row['image']}")
        targets.append({
            "boxes": boxes,
            "labels": torch.tensor([LAYOUT_CLASSES.index(region["label"]) for region in regions], dtype=torch.long),
            "styles": torch.tensor([region.get("styles", [-1.] * 3) for region in regions], dtype=torch.float32).reshape(-1, 3),
            "font_sizes": torch.tensor([region.get("font_size", -1.) for region in regions], dtype=torch.float32),
            "order": torch.tensor([region.get("order", i if row.get("synthetic") else -1)
                                   for i, region in enumerate(regions)], dtype=torch.long),
            "parents": torch.tensor([region.get("parent", -2) for region in regions], dtype=torch.long),
        })
    return {"images": torch.stack(images), "targets": targets}


def order_batch(rows, size):
    height, width = size
    count = max(len(row["pages"]) for row in rows)
    images = torch.zeros((len(rows), count, 3, height, width))
    ranks = torch.full((len(rows), count), -1, dtype=torch.long)
    page_mask = torch.zeros((len(rows), count), dtype=torch.bool)
    layout = torch.zeros((len(rows), count, 8))
    texts = [[""] * count for _ in rows]
    for i, row in enumerate(rows):
        for j, page in enumerate(row["pages"]):
            images[i, j] = page_tensor(load_image(page["image"]), size)
            ranks[i, j] = page.get("rank", -1)
            page_mask[i, j] = True
            layout[i, j] = torch.as_tensor(page.get("layout", [0] * 8))
            texts[i][j] = page.get("text", "")
    return {"images": images, "ranks": ranks, "page_mask": page_mask, "layout": layout, "texts": texts}


def make_loader(task, manifest, split, config, workers=0, seed=42):
    rows = load_records(manifest, task, split)
    collate = partial(ocr_batch, max_width=config["line_width"]) if task == "ocr" else partial(
        {"layout": layout_batch, "order": order_batch}[task], size=config["page_size"]
    )
    return DataLoader(rows, batch_size=config["batch_size"], shuffle=split == "train", num_workers=workers,
                      generator=torch.Generator().manual_seed(seed), collate_fn=collate)


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [to_device(item, device) for item in value]
    return value
