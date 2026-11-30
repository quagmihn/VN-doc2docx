"""Trainable page layout detection and spatial relation modeling."""

import math

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F

LAYOUT_CLASSES = (
    "title", "paragraph", "text_line", "table", "table_cell", "figure",
    "header", "footer", "list_item", "form_field", "signature", "stamp",
    "page_number", "caption", "footnote", "equation", "issuing_organization",
    "document_number", "date_location", "chapter", "clause", "subtitle",
    "national_title", "motto",
)
_STYLE_COUNT = 3  # bold, italic, underline
_BACKGROUND = len(LAYOUT_CLASSES)


def _conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
        nn.GroupNorm(1, out_channels),
        nn.GELU(),
    )


def _decode_boxes(logits):
    center, size = logits.sigmoid().clamp(0.0001, 0.9999).split(2, dim=-1)
    size = size * torch.minimum(center, 1 - center)
    return torch.cat((center - size, center + size), dim=-1)


def _sample_points(feature, points):
    values = F.grid_sample(feature, 2 * points - 1, align_corners=False, padding_mode="border")
    return values.permute(0, 2, 3, 1)


class LayoutModel(nn.Module):
    """CNN set detector, optionally refined with FPN and geometric attention."""

    def __init__(
        self, variant="baseline", hidden_dim=48, num_queries=64, num_heads=4, use_relations=True
    ):
        super().__init__()
        if variant not in {"baseline", "improved"}:
            raise ValueError(f"Unknown layout variant {variant!r}")
        if hidden_dim < 2 or num_queries < 1:
            raise ValueError("hidden_dim must be at least 2 and num_queries must be positive")
        if variant == "improved" and use_relations and (num_heads < 1 or hidden_dim % num_heads):
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.variant = variant
        self.use_relations = variant == "improved" and use_relations
        self.backbone = nn.Sequential(
            _conv(3, hidden_dim // 2),
            _conv(hidden_dim // 2, hidden_dim),
            _conv(hidden_dim, hidden_dim),
        )
        self.query_embedding = nn.Embedding(num_queries, hidden_dim)
        self.proposals = nn.Linear(hidden_dim, 4)
        self.proposal_classes = nn.Linear(hidden_dim, _BACKGROUND + 1)
        self.styles = nn.Linear(hidden_dim, _STYLE_COUNT)
        self.font_size = nn.Linear(hidden_dim, 1)
        grid_edge = math.ceil(math.sqrt(num_queries))
        axis = (torch.arange(grid_edge) + 0.5) / grid_edge
        ys, xs = torch.meshgrid(axis, axis, indexing="ij")
        # Spread query centers across the whole page, including partial last rows.
        indices = torch.linspace(0, grid_edge**2 - 1, num_queries).round().long()
        anchors = torch.stack((xs.flatten()[indices], ys.flatten()[indices]), dim=-1)
        self.register_buffer("anchor_centers", anchors)
        nn.init.zeros_(self.proposals.weight)
        nn.init.zeros_(self.proposals.bias)

        if variant == "improved":
            self.lateral = nn.ModuleList(nn.Conv2d(hidden_dim, hidden_dim, 1) for _ in range(2))
            self.roi_projection = nn.Linear(2 * hidden_dim, hidden_dim)
            if self.use_relations:
                self.geometry_bias = nn.Sequential(
                    nn.Linear(4, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, num_heads)
                )
                self.relation_norm = nn.LayerNorm(hidden_dim)
                self.relation_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
                self.relation_feedforward = nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, 2 * hidden_dim),
                    nn.GELU(),
                    nn.Linear(2 * hidden_dim, hidden_dim),
                )
            self.box_refinement = nn.Linear(hidden_dim, 4)
            self.class_refinement = nn.Linear(hidden_dim, _BACKGROUND + 1)
            self.parent_query = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.parent_key = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.root_score = nn.Linear(hidden_dim, 1)
            self.order_score = nn.Linear(hidden_dim, 1)
            axis = torch.tensor([0.25, 0.75])
            ys, xs = torch.meshgrid(axis, axis, indexing="ij")
            self.register_buffer("roi_points", torch.stack((xs.flatten(), ys.flatten()), dim=-1))

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        low = self.backbone[1](self.backbone[0](images))
        high = self.backbone[2](low)
        centers = self.anchor_centers.expand(images.shape[0], -1, -1)
        tokens = _sample_points(high, centers.unsqueeze(2)).squeeze(2) + self.query_embedding.weight
        anchors = torch.cat((centers.logit(), torch.zeros_like(centers)), dim=-1)
        raw_boxes = self.proposals(tokens) + anchors
        boxes = _decode_boxes(raw_boxes)
        output = {"boxes": boxes, "logits": self.proposal_classes(tokens)}
        if self.variant == "improved":
            p3 = self.lateral[1](high)
            p2 = self.lateral[0](low) + F.interpolate(p3, low.shape[-2:], mode="nearest")
            sizes = boxes[..., 2:] - boxes[..., :2]
            points = boxes[..., None, :2] + sizes.unsqueeze(2) * self.roi_points
            local = torch.cat([_sample_points(level, points).mean(dim=2) for level in (p2, p3)], dim=-1)
            tokens = tokens + self.roi_projection(local)
            if self.use_relations:
                positions = torch.cat((boxes[..., :2] + sizes / 2, sizes.clamp_min(1e-6).log()), dim=-1)
                pairs = positions.unsqueeze(2) - positions.unsqueeze(1)
                bias = self.geometry_bias(pairs).permute(0, 3, 1, 2).flatten(0, 1)
                # TransformerEncoderLayer's fused inference path treats this float bias as a mask.
                normalized = self.relation_norm(tokens)
                related, _ = self.relation_attention(
                    normalized, normalized, normalized, attn_mask=bias, need_weights=False
                )
                tokens = tokens + related
                tokens = tokens + self.relation_feedforward(tokens)
            affinity = self.parent_query(tokens) @ self.parent_key(tokens).transpose(1, 2)
            affinity = affinity / math.sqrt(tokens.shape[-1])
            diagonal = torch.eye(affinity.shape[-1], dtype=torch.bool, device=affinity.device)
            affinity = affinity.masked_fill(diagonal, torch.finfo(affinity.dtype).min)
            output.update(
                proposal_boxes=boxes,
                proposal_logits=output["logits"],
                boxes=_decode_boxes(raw_boxes + self.box_refinement(tokens)),
                logits=output["logits"] + self.class_refinement(tokens),
                parents=torch.cat((affinity, self.root_score(tokens)), dim=-1),
                order=self.order_score(tokens).squeeze(-1),
            )
        else:
            output["order"] = boxes[..., 1] + 0.001 * boxes[..., 0]
        output.update(styles=self.styles(tokens), font_sizes=F.softplus(self.font_size(tokens).squeeze(-1)))
        return output


def _pairwise_box_scores(boxes, targets):
    low, high = boxes[:, None, :2], boxes[:, None, 2:]
    target_low, target_high = targets[None, :, :2], targets[None, :, 2:]
    intersection = (torch.minimum(high, target_high) - torch.maximum(low, target_low)).clamp_min(0)
    intersection = intersection.prod(dim=-1)
    union = (high - low).prod(dim=-1) + (target_high - target_low).prod(dim=-1) - intersection
    enclosing = (torch.maximum(high, target_high) - torch.minimum(low, target_low)).prod(dim=-1)
    eps = torch.finfo(boxes.dtype).tiny
    iou = intersection / union.clamp_min(eps)
    return iou, iou - (enclosing - union) / enclosing.clamp_min(eps)


@torch.no_grad()
def _match(boxes, logits, truth, labels):
    if len(truth) > len(boxes):
        raise ValueError(f"Layout target contains {len(truth)} regions for {len(boxes)} queries")
    if not len(truth):
        empty = labels.new_empty(0)
        return empty, empty
    _, giou = _pairwise_box_scores(boxes.float(), truth.float())
    cost = (
        5 * torch.cdist(boxes.float(), truth.float(), p=1)
        - 2 * giou
        - logits.float().softmax(-1)[:, labels]
    )
    queries, targets = linear_sum_assignment(cost.cpu().numpy())
    return labels.new_tensor(queries), labels.new_tensor(targets)


def _structure_terms(boxes, order_scores, target):
    zero = boxes.sum() * 0 + order_scores.sum() * 0
    containment = zero
    ordering = zero
    if (parents := target.get("parents")) is not None:
        children = (parents >= 0).nonzero().squeeze(1)
        if children.numel():
            parent_boxes = boxes[parents[children]]
            child_boxes = boxes[children]
            outside = torch.cat((parent_boxes[:, :2] - child_boxes[:, :2],
                                 child_boxes[:, 2:] - parent_boxes[:, 2:]), dim=-1)
            containment = outside.clamp_min(0).sum(dim=-1).mean()
    if (ranks := target.get("order")) is not None:
        known = ranks >= 0
        earlier = (ranks[:, None] < ranks[None, :]) & known[:, None] & known[None, :]
        differences = order_scores[None, :] - order_scores[:, None]
        if earlier.any():
            ordering = F.softplus(-differences[earlier]).mean()
    return containment, ordering


def structure_consistency_loss(boxes, order_scores, target, reading_order_multiplier=1.0):
    """Penalize containment and reading order violations among annotated regions.

    Box and score rows are aligned with ground truth. Parent -1 denotes an
    annotated root, -2 denotes unknown; negative ranks denote unknown order.
    """
    containment, ordering = _structure_terms(boxes, order_scores, target)
    return containment + reading_order_multiplier * ordering


def _detection_losses(boxes, logits, truth, labels, match):
    queries, regions = match
    labels_by_query = labels.new_full((len(logits),), _BACKGROUND)
    labels_by_query[queries] = labels[regions]
    class_weights = logits.new_ones(_BACKGROUND + 1)
    class_weights[-1] = 0.1
    class_loss = F.cross_entropy(logits, labels_by_query, weight=class_weights)
    if not len(regions):
        return class_loss, boxes.sum() * 0, boxes.sum() * 0
    target_boxes = truth[regions]
    _, giou = _pairwise_box_scores(boxes[queries].float(), target_boxes.float())
    return class_loss, F.l1_loss(boxes[queries], target_boxes), (1 - giou.diag()).mean()


def training_loss(model, batch, weights=None, options=None):
    weights = {
        "class": 1.0, "bbox": 5.0, "giou": 2.0, "style": 1.0,
        "font": 1.0, "parent": 1.0, "structure": 1.0, "proposal": 0.5,
        **(weights or {}),
    }
    output = model(batch["images"])
    loss = output["boxes"].sum() * 0
    for i, target in enumerate(batch["targets"]):
        boxes, logits = output["boxes"][i], output["logits"][i]
        target = {key: target[key].to(boxes.device) for key in
                  ("boxes", "labels", "styles", "font_sizes", "order", "parents") if key in target}
        truth, labels = target["boxes"], target["labels"]
        queries, regions = _match(boxes, logits, truth, labels)
        detection = _detection_losses(boxes, logits, truth, labels, (queries, regions))
        loss = loss + sum(weights[key] * value for key, value in
                          zip(("class", "bbox", "giou"), detection))
        # Every region receives a query; restore annotation order for pairwise supervision.
        matched = torch.empty_like(queries)
        matched[regions] = queries
        if (styles := target.get("styles")) is not None:
            known = styles >= 0
            if known.any():
                loss = loss + weights["style"] * F.binary_cross_entropy_with_logits(
                    output["styles"][i, matched][known], styles[known].float()
                )
        if (font_sizes := target.get("font_sizes")) is not None:
            known = font_sizes >= 0
            if known.any():
                loss = loss + weights["font"] * F.smooth_l1_loss(
                    output["font_sizes"][i, matched][known].log1p(), font_sizes[known].float().log1p()
                )
        if model.variant == "improved":
            proposal_boxes, proposal_logits = output["proposal_boxes"][i], output["proposal_logits"][i]
            proposal_match = _match(proposal_boxes, proposal_logits, truth, labels)
            proposal = _detection_losses(proposal_boxes, proposal_logits, truth, labels, proposal_match)
            loss = loss + weights["proposal"] * sum(
                weights[key] * value for key, value in zip(("class", "bbox", "giou"), proposal)
            )
            if (parents := target.get("parents")) is not None and (known := parents >= -1).any():
                root = len(boxes)
                parent_queries = parents.new_full((int(known.sum()),), root)
                has_parent = parents[known] >= 0
                parent_queries[has_parent] = matched[parents[known][has_parent]]
                loss = loss + weights["parent"] * F.cross_entropy(
                    output["parents"][i, matched[known]], parent_queries
                )
            loss = loss + weights["structure"] * structure_consistency_loss(
                boxes[matched], output["order"][i, matched], target, weights.get("reading_order_multiplier", 1.)
            )
    return loss / len(batch["targets"])


@torch.no_grad()
def predict(model, batch, options=None):
    """Return page-wise detections with local indices for predicted parents."""
    options = options or {}
    score_threshold = options.get("score_threshold", 0.25)
    max_detections = options.get("max_detections", len(model.anchor_centers))
    if not 0 <= score_threshold <= 1 or max_detections < 0:
        raise ValueError("Invalid score_threshold or max_detections")
    output = model(batch["images"])
    probabilities = output["logits"].softmax(-1)
    scores, labels = probabilities[..., :-1].max(-1)
    pages = []
    for i in range(len(scores)):
        selected = (scores[i] >= score_threshold).nonzero().squeeze(1)
        ranked = selected[scores[i, selected].argsort(descending=True, stable=True)][:max_detections]
        ordered = ranked[output["order"][i, ranked].argsort(stable=True)]
        boxes = output["boxes"][i, ordered]
        parent_indices = [None] * len(ordered)
        if "parents" in output and len(ordered):
            area = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
            tolerance = 0.02
            contains = (
                (boxes[None, :, :2] <= boxes[:, None, :2] + tolerance).all(dim=-1)
                & (boxes[None, :, 2:] >= boxes[:, None, 2:] - tolerance).all(dim=-1)
                & (area[None, :] > area[:, None])
            )
            parents = output["parents"][i, ordered]
            parent_scores = parents[:, ordered].masked_fill(~contains, -torch.inf)
            choices = torch.cat((parent_scores, parents[:, -1:]), dim=-1).argmax(dim=-1).tolist()
            parent_indices = [parent if parent < len(ordered) else None for parent in choices]
        selected_scores = scores[i, ordered].tolist()
        selected_labels = labels[i, ordered].tolist()
        styles = output["styles"][i, ordered].sigmoid().tolist()
        fonts = output["font_sizes"][i, ordered].tolist()
        pages.append([
            {"label": LAYOUT_CLASSES[label], "box": box, "confidence": confidence,
             "styles": style, "font_size": font, "order": rank, "parent": parent}
            for rank, (label, box, confidence, style, font, parent) in enumerate(zip(
                selected_labels, boxes.tolist(), selected_scores, styles, fonts, parent_indices
            ))
        ])
    return pages


def metrics(predictions, batch):
    from evaluation.layout_metrics import layout_metrics

    return layout_metrics(predictions, batch["targets"], LAYOUT_CLASSES)
