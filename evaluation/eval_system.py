"""Score reconstructed DocumentIR against aligned annotations and optional PDF renders."""

import argparse
from collections import Counter
from itertools import combinations, zip_longest
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from evaluation.layout_metrics import _iou, layout_metrics
from evaluation.ocr_metrics import metrics as ocr_metrics
from evaluation.order_metrics import _summarize
from fusion.adaptive_fusion import reconstruction_score
from schemas import DocumentIR, Style


COMPONENTS = ("text", "layout", "style", "order", "structure", "render")
STYLE_FIELDS = tuple(name for name in Style.model_fields if name != "source")


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _mean_known(values):
    known = [value for value in values if value is not None]
    return _ratio(sum(known), len(known))


def _page_text(page):
    if page is None:
        return ""
    lines = []
    for block in sorted(page.blocks, key=lambda item: item.order):
        if block.parent_id is not None:
            continue
        if block.label == "table" and block.cells:
            lines.extend(cell.text for cell in sorted(block.cells, key=lambda cell: (cell.row, cell.column)))
        else:
            lines.append(block.text)
    return "\n".join(text for text in lines if text)


def _detections(page):
    if page is None:
        return []
    return [
        {
            "label": block.label,
            "confidence": block.confidence,
            "box": (block.box.x1 / page.width, block.box.y1 / page.height,
                    block.box.x2 / page.width, block.box.y2 / page.height),
        }
        for block in page.blocks
    ]


def _match_blocks(left, right):
    if not left or not right:
        return {}
    boxes = np.array([item["box"] for item in right])
    labels = np.array([item["label"] for item in right])
    overlaps = np.stack([
        _iou(np.array(item["box"]), boxes) * (item["label"] == labels)
        for item in left
    ])
    eligible = overlaps >= 0.50
    # First maximize match count, then maximize total IoU.
    rows, columns = linear_sum_assignment(eligible * (1 + min(overlaps.shape) + overlaps), maximize=True)
    return {int(row): int(column) for row, column in zip(rows, columns, strict=True) if eligible[row, column]}


def _ordered_blocks(page):
    return sorted(range(len(page.blocks)), key=lambda i: page.blocks[i].order)


def _cell_keys(block):
    return {(cell.row, cell.column, cell.row_span, cell.column_span) for cell in block.cells}


def _attributes(page_pairs, target_pages, predicted_pages):
    count = Counter()
    font_error = 0.0
    for (reference, prediction), left, right in zip(page_pairs, target_pages, predicted_pages, strict=True):
        left_blocks = reference.blocks if reference else []
        right_blocks = prediction.blocks if prediction else []
        matched = _match_blocks(left, right)
        matches_by_id = {left_blocks[i].id: right_blocks[j].id for i, j in matched.items()}
        count["reference_edges"] += sum(item.parent_id is not None for item in left_blocks)
        count["prediction_edges"] += sum(item.parent_id is not None for item in right_blocks)
        count["reference_cells"] += sum(len(item.cells) for item in left_blocks)
        count["prediction_cells"] += sum(len(item.cells) for item in right_blocks)
        for i, known in enumerate(left_blocks):
            found = right_blocks[matched[i]] if i in matched else None
            for field in STYLE_FIELDS:
                target = getattr(known.style, field)
                if target is None:
                    continue
                count["style_support"] += 1
                value = getattr(found.style, field) if found else None
                if value is None:
                    continue
                if isinstance(target, float):
                    count["style_correct"] += math.isclose(value, target, abs_tol=0.5)
                else:
                    count["style_correct"] += target == value
                if field == "size_pt":
                    font_error += abs(value - target)
                    count["font_support"] += 1
            if found is None:
                continue
            if known.parent_id is not None and known.parent_id in matches_by_id:
                count["edge_matches"] += found.parent_id == matches_by_id[known.parent_id]
            count["cell_matches"] += len(_cell_keys(known) & _cell_keys(found))
        if reference is not None:
            for first, second in combinations(_ordered_blocks(reference), 2):
                count["block_pairs"] += 1
                if first in matched and second in matched:
                    count["block_correct"] += right_blocks[matched[first]].order < right_blocks[matched[second]].order
    result = {
        "style_accuracy": _ratio(count["style_correct"], count["style_support"]),
        "font_size_mae": _ratio(font_error, count["font_support"]),
        "block_pairwise_accuracy": _ratio(count["block_correct"], count["block_pairs"]),
        "parent_edge_f1": _ratio(2 * count["edge_matches"], count["reference_edges"] + count["prediction_edges"]),
        "cell_f1": _ratio(2 * count["cell_matches"], count["reference_cells"] + count["prediction_cells"]),
    }
    result.update({key: count[key] for key in ("style_support", "font_support", "block_pairs", "reference_edges",
                                               "prediction_edges", "reference_cells", "prediction_cells")})
    return result


def _pdf_similarity(reference, prediction, size=384):
    """Ink-weighted similarity on corresponding page positions at a common raster size."""
    import pymupdf
    from PIL import Image

    def ink(page):
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(size / page.rect.width, size / page.rect.height),
                                 colorspace=pymupdf.csGRAY)
        image = Image.frombytes("L", (pixmap.width, pixmap.height), pixmap.samples)
        return 1 - np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=float) / 255

    if reference is None and prediction is None:
        return {"ink_similarity": None, "pages_compared": 0}
    if reference is None or prediction is None:
        raise ValueError("Both PDF renders must be supplied together")
    scores = []
    with pymupdf.open(reference) as left, pymupdf.open(prediction) as right:
        if not left.is_pdf or not right.is_pdf or not left.page_count or not right.page_count:
            raise ValueError("Render comparison requires two nonempty PDFs")
        for first, second in zip_longest(left, right):
            if first is None or second is None:
                scores.append(0.0)
                continue
            a, b = ink(first), ink(second)
            union = np.maximum(a, b).sum()
            scores.append(float(np.minimum(a, b).sum() / union) if union else 1.0)
    return {"ink_similarity": sum(scores) / len(scores), "pages_compared": len(scores)}


def _composite(components, weights):
    if any(value is None for value in components.values()):
        return None
    return reconstruction_score(components, weights)


def evaluate(reference, prediction, reference_render=None, prediction_render=None, weights=None):
    """Pages must share source IDs, and boxes must use aligned, normalized page frames."""
    weights = dict.fromkeys(COMPONENTS, 1.0) if weights is None else weights
    if not isinstance(weights, dict) or set(weights) != set(COMPONENTS) or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
        for value in weights.values()
    ):
        raise ValueError("Supply one finite positive weight per component")
    largest = max(weights.values())
    weights = {name: value / largest for name, value in weights.items()}
    weights = {name: value / sum(weights.values()) for name, value in weights.items()}

    left_pages = {page.source_id: page for page in reference.pages}
    right_pages = {page.source_id: page for page in prediction.pages}
    page_pairs = [(left_pages.get(id_), right_pages.get(id_)) for id_ in sorted(left_pages.keys() | right_pages.keys())]
    paired_text = [(_page_text(left), _page_text(right)) for left, right in page_pairs]
    text = ocr_metrics([{"text": pred} for _, pred in paired_text],
                       {"texts": [truth for truth, _ in paired_text]})
    text = {key: text[key] for key in ("cer", "wer", "der", "numeric_accuracy", "exact_match", "samples")}
    text_score = max(0.0, 1 - (text["cer"] + text["wer"]) / 2) if any(a or b for a, b in paired_text) else None

    targets = [_detections(left) for left, _ in page_pairs]
    detections = [_detections(right) for _, right in page_pairs]
    classes = sorted({item["label"] for row in targets for item in row})
    indices = {label: i for i, label in enumerate(classes)}
    labels_and_boxes = [
        {"boxes": torch.tensor([item["box"] for item in row]).reshape(-1, 4),
         "labels": torch.tensor([indices[item["label"]] for item in row], dtype=torch.long)}
        for row in targets
    ]
    layout = layout_metrics(detections, labels_and_boxes, classes)
    layout = {key: layout[key] for key in ("map50", "map50_95", "mean_matched_iou", "precision50", "recall50")}
    layout["reference_blocks"] = sum(map(len, targets))
    layout["prediction_blocks"] = sum(map(len, detections))
    p, r = layout["precision50"], layout["recall50"]
    layout["f1_50"] = 2 * p * r / (p + r) if p + r else 0.0
    layout_score = (layout["map50_95"] + layout["f1_50"]) / 2 if any(targets + detections) else None

    attrs = _attributes(page_pairs, targets, detections)
    visible_ranks = [left_pages[page_id].position for page_id in right_pages if page_id in left_pages]
    order = _summarize([visible_ranks])
    reference_pairs = len(left_pages) * (len(left_pages) - 1) // 2
    order["visible_pairwise_accuracy"] = order.pop("pairwise_accuracy")
    correct = order["visible_pairwise_accuracy"] * order["pair_count"]
    order["page_pairwise_accuracy"] = _ratio(correct, reference_pairs)
    order["reference_pair_count"] = reference_pairs
    order["exact_sequence_match"] = float(list(left_pages) == list(right_pages))
    order["block_pairwise_accuracy"] = attrs["block_pairwise_accuracy"]
    order["block_pairs"] = attrs["block_pairs"]
    # Weight page sequence equality alongside pair ordering so extra pages reduce the score.
    order_score = _mean_known([order["exact_sequence_match"], order["page_pairwise_accuracy"],
                               order["block_pairwise_accuracy"]])

    structure = {key: attrs[key] for key in ("parent_edge_f1", "cell_f1", "reference_edges", "prediction_edges",
                                             "reference_cells", "prediction_cells")}
    render = _pdf_similarity(reference_render, prediction_render)
    components = {
        "text": text_score,
        "layout": layout_score,
        "style": attrs["style_accuracy"],
        "order": order_score,
        "structure": _mean_known([structure["parent_edge_f1"], structure["cell_f1"]]),
        "render": render["ink_similarity"],
    }
    sensitivity = {
        name: {label: _composite(components, {**weights, name: weights[name] * factor})
               for label, factor in (("half", 0.5), ("double", 2.0))}
        for name in COMPONENTS
    }
    return {
        "synthetic": any(doc.mode != "research" or
                         "At least one checkpoint was trained on synthetic data." in doc.warnings
                         for doc in (reference, prediction)),
        "score": _composite(components, weights),
        "components": components,
        "weights": weights,
        "sensitivity": sensitivity,
        "raw": {"text": text, "layout": layout, "order": order, "structure": structure, "render": render,
                "style": {key: attrs[key] for key in ("style_accuracy", "style_support", "font_size_mae", "font_support")}},
    }


def read_document(path):
    return DocumentIR.model_validate_json(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--reference-render", help="Reference PDF on the same target page frames")
    parser.add_argument("--prediction-render", help="Rendered prediction PDF")
    parser.add_argument("--weights", type=Path, help="JSON object with a positive weight per component")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(read_document(args.reference), read_document(args.prediction),
                      args.reference_render, args.prediction_render,
                      json.loads(args.weights.read_text(encoding="utf-8")) if args.weights else None)
    result["inputs"] = {name: getattr(args, name) for name in
                        ("reference", "prediction", "reference_render", "prediction_render")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
