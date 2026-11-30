"""Layout-first reconstruction and explicit synthetic fixture mode."""
import hashlib
import json
from pathlib import Path
import re

import torch

from data.preprocessing import preprocess
from fusion.adaptive_fusion import adaptive_weights, calibrate, reconcile
from fusion.local_ai_evaluator import score_candidates
from schemas import Box, DocumentIR, LayoutBlock, PageIR, Style, TableCell, TextHypothesis
from training.batches import layout_batch, ocr_batch, order_batch, to_device
from training.engine import hardware, load_model, read_config


OCR_CLASSES = {"title", "subtitle", "paragraph", "text_line", "list_item", "header", "footer",
               "page_number", "caption", "footnote", "national_title", "motto", "issuing_organization",
               "document_number", "date_location", "chapter", "clause", "form_field", "table_cell"}
ASSET_CLASSES = {"figure", "equation", "signature", "stamp"}


def _box(coords, image, normalized=False):
    x1, y1, x2, y2 = coords
    if normalized:
        x1, x2, y1, y2 = x1 * image.width, x2 * image.width, y1 * image.height, y2 * image.height
    return Box(x1=max(0, x1), y1=max(0, y1), x2=min(image.width, x2), y2=min(image.height, y2))


def _coordinates(box):
    return (box.x1, box.y1, box.x2, box.y2)


def _demo(paths, images, transforms, manifest):
    manifest = Path(manifest).resolve()
    records = json.loads(manifest.read_text(encoding="utf-8"))
    matches = []
    for path in paths:
        try:
            relative = Path(path).resolve().relative_to(manifest.parent).as_posix()
            matches.append(records[relative])
        except (ValueError, KeyError) as exc:
            raise ValueError("synthetic demo accepts only listed input paths in its local manifest") from exc
    if len({m["document"] for m in matches}) != 1:
        raise ValueError("synthetic demo accepts one document at a time")
    permutation = sorted(range(len(paths)), key=lambda i: matches[i]["rank"])
    pages = []
    for position, index in enumerate(permutation):
        image, match = images[index], matches[index]
        blocks = []
        for order, item in enumerate(match["regions"]):
            cells = [TableCell(**{key: value for key, value in cell.items() if key != "bbox"},
                               box=_box(cell["bbox"], image), confidence=1) for cell in item.get("cells", [])]
            style = (item.get("styles") or [False] * 3)
            blocks.append(LayoutBlock(id=f"{index}:{order}", label=item["label"], box=_box(item["bbox"], image),
                                      order=order, text=item.get("text", ""), cells=cells, confidence=1,
                                      style=Style(bold=style[0], italic=style[1], underline=style[2], size_pt=item.get("font_size"))))
        pages.append(PageIR(source_id=index, position=position, width=image.width, height=image.height,
                            source_to_processed=transforms[index].tolist(), blocks=blocks, columns=match.get("columns", 1)))
    return DocumentIR(document_id=matches[0]["document"], mode="synthetic-demo", pages=pages,
                      page_order_candidates=[permutation], warnings=["Synthetic fixture metadata supplied ground truth."])


def _contains(outer, inner):
    return outer.x1 <= inner.x1 and outer.y1 <= inner.y1 and outer.x2 >= inner.x2 and outer.y2 >= inner.y2


def _table_cells(table_index, blocks, parents):
    table = blocks[table_index]
    indexed = [(i, b) for i, b in enumerate(blocks) if b.label == "table_cell" and
               (parents[i] == table_index or parents[i] is None and _contains(table.box, b.box))]
    if not indexed:
        return []
    widths = sorted(b.box.x2 - b.box.x1 for _, b in indexed)
    heights = sorted(b.box.y2 - b.box.y1 for _, b in indexed)

    def boundaries(values, epsilon):
        result = []
        for value in sorted(values):
            if not result or value - result[-1] > epsilon:
                result.append(value)
        return result

    xs = boundaries([x for _, b in indexed for x in (b.box.x1, b.box.x2)], widths[0] * .18)
    ys = boundaries([y for _, b in indexed for y in (b.box.y1, b.box.y2)], heights[0] * .18)
    cells, occupied = [], set()
    for _, block in sorted(indexed, key=lambda pair: -pair[1].confidence):
        x1, y1, x2, y2 = _coordinates(block.box)
        col, col_end = [min(range(len(xs)), key=lambda i: abs(xs[i] - x)) for x in (x1, x2)]
        row, row_end = [min(range(len(ys)), key=lambda i: abs(ys[i] - y)) for y in (y1, y2)]
        area = {(r, c) for r in range(row, row_end) for c in range(col, col_end)}
        if area and area.isdisjoint(occupied):
            cells.append(TableCell(row=row, column=col, row_span=row_end - row, column_span=col_end - col,
                                   text=block.text, box=block.box, confidence=block.confidence))
            occupied.update(area)
    return cells


def _structure(detections, image, index, asset_dir):
    blocks, parents = [], []
    for i, item in enumerate(detections):
        box = _box(item["box"], image, normalized=True)
        estimated = item.get("styles") if item.get("styles_reliable", False) else None
        path = None
        if asset_dir is not None and item["label"] in ASSET_CLASSES:
            asset_dir.mkdir(parents=True, exist_ok=True)
            # Source pixels are preserved as assets; no handwriting or stamp synthesis.
            cropped = image.crop(_coordinates(box))
            fingerprint = hashlib.sha256(cropped.tobytes()).hexdigest()[:16]
            path = str((asset_dir / f"p{index}-b{i}-{fingerprint}.png").resolve())
            if cropped.width and cropped.height:
                cropped.save(path)
            else:
                path = None
        blocks.append(LayoutBlock(id=f"{index}:{i}", label=item["label"], box=box, order=i,
                                  image_path=path, confidence=item["confidence"],
                                  style=Style(bold=estimated[0] >= .5 if estimated else None,
                                              italic=estimated[1] >= .5 if estimated else None,
                                              underline=estimated[2] >= .5 if estimated else None,
                                              size_pt=min(item["font_size"], 144) if estimated and item.get("font_size", 0) > 0 else None)))
        parents.append(item.get("parent"))
    for i, block in enumerate(blocks):
        parent = parents[i]
        if not isinstance(parent, int) or not 0 <= parent < len(blocks) or not _contains(blocks[parent].box, block.box):
            parent = None
        if block.label == "table_cell":
            containing = [k for k, target in enumerate(blocks)
                          if target.label == "table" and _contains(target.box, block.box)]
            if parent not in containing:
                parent = min(containing, key=lambda k: (blocks[k].box.x2 - blocks[k].box.x1) *
                             (blocks[k].box.y2 - blocks[k].box.y1), default=None)
        elif block.label != "text_line" or parent is not None and blocks[parent].label not in OCR_CLASSES - {"text_line"}:
            parent = None
        parents[i] = parent
    return blocks, parents


def _crop_targets(blocks, parents):
    for i, block in enumerate(blocks):
        if block.label not in OCR_CLASSES:
            continue
        # Prefer individual lines when the layout graph provides child text lines.
        if any(parent == i and blocks[j].label == "text_line" for j, parent in enumerate(parents)):
            continue
        yield i, block


def _continuity(permutation, texts):
    if len(permutation) < 2:
        return 1.0
    tokens = [set(re.findall(r"\w+", text.casefold())) for text in texts]
    total = 0.0
    for a, b in zip(permutation, permutation[1:]):
        total += len(tokens[a] & tokens[b]) / max(1, len(tokens[a] | tokens[b]))
    return total / (len(permutation) - 1)


def _order_pages(api, model, pages, page_size, device, options):
    """Rank long documents coarsely, then run bounded relational decoding."""
    limit = int(options.get("max_pages_per_chunk", 24))
    if limit < 2:
        raise ValueError("max_pages_per_chunk must be at least two")

    def predict(indices):
        document = [{"pages": [pages[index] for index in indices]}]
        return api.predict(model, to_device(order_batch(document, page_size), device), options)[0]

    size = len(pages)
    if size <= limit:
        return predict(list(range(size)))
    scores = []
    for start in range(0, size, limit):
        batch = order_batch([{"pages": [item]} for item in pages[start:start + limit]], page_size)
        scores.extend(model(to_device(batch, device), options)["rank_scores"][:, 0].tolist())
    coarse = sorted(range(size), key=scores.__getitem__)
    alternatives, confidences = [], []
    for start in range(0, size, limit):
        indices = coarse[start:start + limit]
        part = predict(indices)
        alternatives.append([[indices[i] for i in item["permutation"]] for item in part["candidates"]])
        confidences.append(part["confidence"])
    result = [{"permutation": [page for group in alternatives for page in group[0]], "confidence": min(confidences)}]
    for varying, group in enumerate(alternatives):
        if len(result) >= int(options.get("top_k", 3)):
            break
        if len(group) > 1:
            candidate = [page for j, chunk in enumerate(alternatives) for page in chunk[int(j == varying)]]
            result.append({"permutation": candidate, "confidence": .95 * min(confidences)})
    return {**result[0], "candidates": result, "flags": {"approximate_chunks": len(alternatives)}}


@torch.inference_mode()
def reconstruct(paths, checkpoints=None, *, config=None, demo_manifest=None, device=None,
                allow_synthetic_checkpoints=False, asset_dir=None, local_ai=None, fusion_weights=None):
    paths = list(paths)
    if not paths:
        raise ValueError("at least one input image is required")
    if demo_manifest is None and (not checkpoints or set(checkpoints) != {"ocr", "layout", "order"}):
        raise ValueError("three independent checkpoints are required; use explicit --demo-manifest for fixture mode")
    if demo_manifest is not None and checkpoints is not None:
        raise ValueError("use either checkpoints or a synthetic demo manifest")
    cfg = read_config(config or Path(__file__).parent / "configs/pipeline.yaml")
    corners = cfg.get("perspective_corners", [None] * len(paths)) if demo_manifest is None else [None] * len(paths)
    if len(corners) != len(paths):
        raise ValueError("perspective_corners must provide one entry per input (or null)")
    sources = [preprocess(path, cfg.get("deskew", False) and demo_manifest is None, points)
               for path, points in zip(paths, corners, strict=True)]
    images, transforms = zip(*sources)
    if demo_manifest is not None:
        return _demo(paths, images, transforms, demo_manifest)
    device, _ = hardware(device)
    if device.type == "cpu":
        torch.set_num_threads(int(cfg.get("cpu_threads", 2)))
    asset_dir = Path(asset_dir) if asset_dir is not None else None
    warnings = []
    telemetry = {"local_ai_attempts": 0, "local_ai_successes": 0} if local_ai else {}
    synthetic = False

    def load(task):
        nonlocal synthetic
        api, model, artifact = load_model(task, checkpoints[task], device)
        if artifact.get("synthetic"):
            if not allow_synthetic_checkpoints:
                raise ValueError(f"{task} checkpoint trained on synthetic data; explicit opt-in required")
            synthetic = True
        return api, model, artifact

    api, model, layout_artifact = load("layout")
    page_blocks, page_parents = [], []
    for index, image in enumerate(images):
        detection = api.predict(model, to_device(layout_batch([{"image": image}], cfg["page_size"]), device), cfg["layout"])[0]
        for item in detection:
            item["styles_reliable"] = bool(layout_artifact.get("styles_supervised"))
        if not detection:
            warnings.append(f"input page {index + 1}: no regions detected")
        blocks, parents = _structure(detection, image, index, asset_dir)
        page_blocks.append(blocks)
        page_parents.append(parents)
    del model
    api, model, _ = load("ocr")
    fusion = cfg.get("fusion", {})
    if fusion_weights is not None:
        tuned = json.loads(Path(fusion_weights).read_text(encoding="utf-8"))
        if tuned.get("split") != "val":
            raise ValueError("fusion weights must come from validation")
        fusion = {**fusion, "priors": tuned["priors"], "temperatures": tuned.get("temperatures", fusion.get("temperatures", [1, 1, 1]))}
    temperatures = fusion.get("temperatures", [1, 1, 1])
    for blocks, parents, image in zip(page_blocks, page_parents, images, strict=True):
        eligible = [(i, block, image.crop(_coordinates(block.box))) for i, block in _crop_targets(blocks, parents)]
        eligible = [(i, block, crop) for i, block, crop in eligible if crop.width and crop.height]
        batch_size = cfg["ocr_batch_size"]
        if batch_size < 1:
            raise ValueError("ocr_batch_size must be positive")
        for start in range(0, len(eligible), batch_size):
            group = eligible[start:start + batch_size]
            batch = to_device(ocr_batch([{"image": crop} for _, _, crop in group], cfg["line_width"]), device)
            for (_, block, _), result in zip(group, api.predict(model, batch, cfg["ocr"]), strict=True):
                candidates = result["hypotheses"]
                judgment = None
                if (local_ai and len(candidates) > 1 and candidates[0]["confidence"] < cfg["uncertain_threshold"]
                        and all(c["text"].islower() and not re.search(r"[^\w \-]|\d", c["text"]) for c in candidates)
                        and set(candidates[0]["text"].split()) == set(candidates[1]["text"].split())):
                    telemetry["local_ai_attempts"] += 1
                    judgment = score_candidates(local_ai["endpoint"], [c["text"] for c in candidates], local_ai["model"])
                    telemetry["local_ai_successes"] += int(judgment is not None)
                reconciled = reconcile(candidates, "text", temperatures[0],
                                       [0.02 * score for score in judgment] if judgment is not None else None)
                block.hypotheses = [TextHypothesis(**candidate) for candidate in reconciled]
                block.text = reconciled[0]["text"]
                block.uncertain = not block.text or reconciled[0]["confidence"] < cfg["uncertain_threshold"] or result.get("uncertain", False)
        # Child boxes are strictly smaller than model-predicted parents.
        # Visit children first so cell text can be consolidated before table export.
        area = lambda i: (blocks[i].box.x2 - blocks[i].box.x1) * (blocks[i].box.y2 - blocks[i].box.y1)
        for i in sorted(range(len(blocks)), key=area):
            block = blocks[i]
            children = [child for j, child in enumerate(blocks) if parents[j] == i and child.text]
            if not block.text and children:
                block.text = "\n".join(child.text for child in children)
                block.uncertain = any(child.uncertain for child in children)
            if block.label == "table":
                block.cells = _table_cells(i, blocks, parents)
                block.uncertain = not block.cells or any(
                    b.uncertain for j, b in enumerate(blocks) if parents[j] == i
                )
            if block.label in OCR_CLASSES and not block.text:
                block.uncertain = True
        for i, parent in enumerate(parents):
            if parent is not None and 0 <= parent < len(blocks):
                blocks[i].parent_id = blocks[parent].id
    del model
    texts = ["\n".join(
        (f"Trang {b.text}" if b.label == "page_number" and b.text.replace("/", "").isdigit() else b.text)
        for b in blocks if b.text and b.parent_id is None
    ) for blocks in page_blocks]
    layout_features = [[len(blocks) / 48,
                        sum(b.label == "title" for b in blocks) / 10,
                        sum(b.label == "table" for b in blocks) / 10,
                        sum(b.label == "text_line" for b in blocks) / 30,
                        sum(b.label == "header" for b in blocks) / 10,
                        sum(b.label == "footer" for b in blocks) / 10,
                        sum(b.label == "signature" for b in blocks) / 5,
                        sum(b.label == "page_number" for b in blocks) / 5] for blocks in page_blocks]
    api, model, _ = load("order")
    order_input = {"pages": [{"image": image, "text": text, "layout": features}
                             for image, text, features in zip(images, texts, layout_features, strict=True)]}
    result = _order_pages(api, model, order_input["pages"], cfg["page_size"], device, cfg["order"])
    del model
    candidates = result["candidates"]
    text_scores = [h.confidence for blocks in page_blocks for b in blocks for h in b.hypotheses[:1]]
    layout_scores = [calibrate(b.confidence, temperatures[1]) for blocks in page_blocks for b in blocks]
    scores = [sum(text_scores) / max(1, len(text_scores)), sum(layout_scores) / max(1, len(layout_scores)),
              calibrate(result["confidence"], temperatures[2])]
    method = fusion.get("mode", "adaptive")
    priors = fusion.get("priors", [1, 1, 1])
    if method not in {"sequential", "uniform", "fixed", "adaptive"}:
        raise ValueError("unknown fusion mode")
    weights = adaptive_weights(scores, [1, 1, 1] if method in {"uniform", "sequential"} else priors,
                               fusion.get("gating_strength", 1.0) if method == "adaptive" else 0.)
    bias = [(weights[2] - 1) * calibrate(item["confidence"], temperatures[2]) +
            .1 * (weights[0] * _continuity(item["permutation"], texts) +
                  weights[1] * bool(page_blocks[item["permutation"][0]] and
                                    page_blocks[item["permutation"][0]][0].label in {"title", "header"}))
            for item in candidates]
    ranked = candidates if method == "sequential" else reconcile(candidates, "permutation", temperatures[2], bias)
    permutation = ranked[0]["permutation"]
    pages = [PageIR(source_id=index, position=pos, width=images[index].width, height=images[index].height,
                    source_to_processed=transforms[index].tolist(), blocks=page_blocks[index])
             for pos, index in enumerate(permutation)]
    uncertain = sum(block.uncertain for blocks in page_blocks for block in blocks)
    if uncertain:
        warnings.append(f"{uncertain} uncertain region(s); inspect the JSON or preview.")
    if synthetic:
        warnings.append("At least one checkpoint was trained on synthetic data.")
    if any(block.label in ASSET_CLASSES and not block.image_path for blocks in page_blocks for block in blocks):
        warnings.append("Some visual regions have no extracted asset.")
    for flag, value in result.get("flags", {}).items():
        if value:
            warnings.append(f"page ordering {flag}: {value}")
    identifier = hashlib.sha256("|".join(map(str, paths)).encode()).hexdigest()[:12]
    return DocumentIR(document_id=identifier, pages=pages, mode="synthetic-checkpoints" if synthetic else "research", warnings=warnings,
                      page_order_candidates=[item["permutation"] for item in ranked], telemetry=telemetry,
                      confidence={**dict(zip(("ocr", "layout", "order"), scores, strict=True)),
                                  **dict(zip(("ocr_weight", "layout_weight", "order_weight"), weights, strict=True))})
