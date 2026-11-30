"""Detection AP and annotation-aware layout attribute metrics."""

from collections import defaultdict
from itertools import combinations

import numpy as np


def _iou(pred, truth):
    if not len(truth):
        return np.empty(0, dtype=float)
    overlap = (np.minimum(pred[2:], truth[:, 2:]) - np.maximum(pred[:2], truth[:, :2])).clip(0)
    intersection = overlap.prod(axis=1)
    union = (pred[2:] - pred[:2]).prod() + (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    return intersection / np.maximum(union - intersection, np.finfo(float).tiny)


def _match_detections(ranked, ground_truth, threshold):
    used = set()
    matches = {}
    positives = np.zeros(len(ranked), dtype=float)
    for rank, (_, page, pred, overlaps) in enumerate(ranked):
        candidates = ground_truth[page]
        available = [
            (overlap, index) for index, overlap in zip(candidates, overlaps)
            if (page, index) not in used and overlap >= threshold
        ]
        if available:
            _, reference = max(available, key=lambda item: item[0])
            used.add((page, reference))
            matches[(page, reference)] = pred
            positives[rank] = 1
    return positives, matches


def _average_precision(positives, n_truth):
    """101-point interpolated AP, for a class with at least one ground truth."""
    if not len(positives):
        return 0.0
    true_positives = np.cumsum(positives)
    recall = true_positives / n_truth
    precision = true_positives / np.arange(1, len(positives) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    indices = recall.searchsorted(np.linspace(0, 1, 101))
    return float(np.append(precision, 0.0)[indices].mean())


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def layout_metrics(predictions, targets, classes):
    """Macro average over classes present in references, AP@[.50:.05:.95].

    Attributes and pairwise order accuracy use class-aware IoU >= .50 matches.
    The support fields make undefined cases (zero denominator) observable.
    """
    if len(predictions) != len(targets):
        raise ValueError("Layout predictions and targets must have the same page count")
    boxes = [target["boxes"].detach().cpu().numpy() for target in targets]
    labels = [target["labels"].detach().cpu().tolist() for target in targets]
    detected = defaultdict(list)
    for page, items in enumerate(predictions):
        for index, item in enumerate(items):
            detected[item["label"]].append((item["confidence"], page, index))

    thresholds = np.linspace(0.50, 0.95, 10)
    class_aps = []
    per_class = {}
    f1_scores = []
    matches = {}
    tp = 0
    iou_sum = 0.0
    for label, name in enumerate(classes):
        ground_truth = [[index for index, value in enumerate(page) if value == label] for page in labels]
        n_truth = sum(map(len, ground_truth))
        if not n_truth:
            if detected[name]:
                per_class.update({f"{name}_precision50": 0.0, f"{name}_recall50": 0.0, f"{name}_support": 0.0})
                f1_scores.append(0.0)
            continue
        ranked = [
            (score, page, index,
             _iou(np.asarray(predictions[page][index]["box"]), boxes[page][ground_truth[page]]))
            for score, page, index in sorted(detected[name], key=lambda item: -item[0])
        ]
        aps = []
        for step, threshold in enumerate(thresholds):
            positives, matched = _match_detections(ranked, ground_truth, threshold)
            aps.append(_average_precision(positives, n_truth))
            if step == 0:
                tp += len(matched)
                matched_count = len(matched)
                per_class.update({f"{name}_precision50": _ratio(matched_count, len(ranked)),
                                  f"{name}_recall50": _ratio(matched_count, n_truth),
                                  f"{name}_support": float(n_truth)})
                f1_scores.append(_ratio(2 * matched_count, len(ranked) + n_truth))
                matches.update(matched)
        class_aps.append(aps)
    for (page, reference), pred in matches.items():
        iou_sum += _iou(np.asarray(predictions[page][pred]["box"]), boxes[page][[reference]])[0]

    style_hits = style_count = 0
    style_tp = style_fp = style_fn = 0
    font_error = 0.0
    font_count = 0
    order_hits = order_pairs = 0
    parent_hits = parent_count = 0
    for page, target in enumerate(targets):
        optional = {key: target[key].detach().cpu().tolist() for key in
                    ("styles", "font_sizes", "order", "parents") if key in target}
        linked = {reference: predictions[page][pred] for (p, reference), pred in matches.items() if p == page}
        for reference, item in linked.items():
            if "styles" in optional and "styles" in item:
                for known, score in zip(optional["styles"][reference], item["styles"]):
                    if known >= 0:
                        prediction, truth = score >= .5, known >= .5
                        style_tp += prediction and truth
                        style_fp += prediction and not truth
                        style_fn += not prediction and truth
                        style_hits += prediction == truth
                        style_count += 1
            if "font_sizes" in optional and "font_size" in item:
                true_size = optional["font_sizes"][reference]
                if true_size >= 0:
                    font_error += abs(item["font_size"] - true_size)
                    font_count += 1
            if "parents" in optional and "parent" in item:
                parent = optional["parents"][reference]
                if parent == -1:
                    parent_count += 1
                    parent_hits += item["parent"] is None
                elif (page, parent) in matches:
                    parent_count += 1
                    parent_hits += item["parent"] == matches[(page, parent)]
        if "order" in optional:
            for first, second in combinations(linked, 2):
                left, right = optional["order"][first], optional["order"][second]
                if min(left, right) >= 0 and left != right:
                    predicted_left = linked[first].get("order", -1)
                    predicted_right = linked[second].get("order", -1)
                    order_pairs += 1
                    if min(predicted_left, predicted_right) >= 0:
                        order_hits += (left - right) * (predicted_left - predicted_right) > 0

    n_truth = sum(map(len, labels))
    n_detected = sum(map(len, predictions))
    return {
        "map50": float(np.asarray(class_aps)[:, 0].mean()) if class_aps else 0.0,
        "map50_95": float(np.mean(class_aps)) if class_aps else 0.0,
        "mean_matched_iou": _ratio(iou_sum, tp),
        "precision50": _ratio(tp, n_detected),
        "recall50": _ratio(tp, n_truth),
        "macro_f1_50": _ratio(sum(f1_scores), len(f1_scores)),
        "style_accuracy": _ratio(style_hits, style_count),
        "style_micro_f1": _ratio(2 * style_tp, 2 * style_tp + style_fp + style_fn),
        "style_support": float(style_count),
        "font_size_mae": _ratio(font_error, font_count),
        "font_size_support": float(font_count),
        "reading_order_accuracy": _ratio(order_hits, order_pairs),
        "reading_order_support": float(order_pairs),
        "parent_accuracy": _ratio(parent_hits, parent_count),
        "parent_support": float(parent_count),
        **per_class,
    }
