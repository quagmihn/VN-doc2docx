"""Permutation-equivariant baseline and multimodal page ordering."""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.order_metrics import metrics


_PAGE_NUMBER = re.compile(r"^\s*(?:trang|page)\s+(\d{1,6})(?:\s*(?:/|trên|of)\s*(\d{1,6}))?\s*$", re.I)


class OrderModel(nn.Module):
    def __init__(self, variant="baseline", hidden_dim=32, text_dim=16, vocab_size=2048):
        super().__init__()
        if variant not in {"baseline", "improved"}:
            raise ValueError(f"Unknown page ordering variant: {variant}")
        if vocab_size < 2:
            raise ValueError("vocab_size must include padding and at least one text token")
        self.variant = variant
        self.vocab_size = vocab_size
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, hidden_dim, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.rank_head = nn.Linear(hidden_dim, 1)
        self.text_embedding = nn.Embedding(vocab_size, text_dim, padding_idx=0)
        self.fuse = nn.Linear(hidden_dim + 2 * text_dim + (10 if variant == "improved" else 2), hidden_dim)
        self.semantic_pair = nn.Sequential(nn.Linear(2 * (hidden_dim + 2 * text_dim), hidden_dim), nn.Tanh())
        self.pair_head = nn.Linear(hidden_dim, 1)
        if variant == "improved":
            self.context = nn.MultiheadAttention(hidden_dim, 1, batch_first=True)
            self.adjacency_head = nn.Linear(hidden_dim, 1)
            self.head_classifier = nn.Linear(hidden_dim, 1)
            self.tail_classifier = nn.Linear(hidden_dim, 1)

    def _encode_text(self, texts, shape, device):
        tokens_by_page = []
        visible_numbers = []
        for pages in texts:
            for index in range(shape[1]):
                page = unicodedata.normalize("NFC", pages[index]) if index < len(pages) else ""
                tokens = re.findall(r"\w+", page.casefold())
                # Preserve separate beginning and ending evidence for adjacent pages.
                token_ids = [
                    1 + int.from_bytes(hashlib.blake2s(token.encode(), digest_size=4).digest(), "little")
                    % (self.vocab_size - 1)
                    for token in (tokens[:64] + tokens[-64:])
                ]
                boundary = min(len(tokens), 64)
                tokens_by_page.extend([token_ids[:boundary], token_ids[boundary:]])
                number, total = _visible_number(page)
                visible_numbers.append([math.log1p(number or 0), math.log1p(total or 0)])
        width = max(1, max(map(len, tokens_by_page), default=0))
        token_ids = torch.tensor(
            [row + [0] * (width - len(row)) for row in tokens_by_page],
            dtype=torch.long, device=device,
        ).reshape(*shape, 2, width)
        counts = token_ids.ne(0).sum(dim=-1, keepdim=True).clamp_min(1)
        embeddings = self.text_embedding(token_ids).sum(dim=-2) / counts
        embeddings = embeddings.flatten(start_dim=-2)
        numbers = embeddings.new_tensor(visible_numbers).reshape(*shape, 2)
        return embeddings, numbers

    def forward(self, batch, options=None):
        options = options or {}
        mask = batch["page_mask"]
        images = batch["images"]
        visual = self.backbone(images.flatten(0, 1)).reshape(*mask.shape, self.rank_head.in_features)
        if not options.get("use_visual", True):
            visual = torch.zeros_like(visual)
        text, numbers = self._encode_text(batch.get("texts", [[] for _ in mask]), mask.shape, images.device)
        if not options.get("use_text", True):
            text, numbers = torch.zeros_like(text), torch.zeros_like(numbers)
        modalities = [visual, text, numbers]
        if self.variant == "improved":
            layout = batch["layout"].to(visual)
            modalities.append(layout if options.get("use_layout", True) else torch.zeros_like(layout))
        features = self.fuse(torch.cat(modalities, dim=-1))
        if self.variant == "improved":
            # Keep softmax defined for a batch row without pages.
            key_padding_mask = ~mask & mask.any(dim=1, keepdim=True)
            if mask.size(1):
                context, _ = self.context(features, features, features,
                                          key_padding_mask=key_padding_mask, need_weights=False)
                features = features + context
        scores = self.rank_head(features).squeeze(-1).masked_fill(~mask, 0)
        differences = scores[:, None, :] - scores[:, :, None]
        valid = mask[:, :, None] & mask[:, None, :]
        output = {"rank_scores": scores, "page_mask": mask}
        semantic = torch.cat((features, text), dim=-1)
        left = semantic.unsqueeze(2).expand(-1, -1, semantic.size(1), -1)
        right = left.transpose(1, 2)
        relations = self.semantic_pair(torch.cat((left, right), dim=-1))
        directional = self.pair_head(relations).squeeze(-1)
        differences = differences + (directional - directional.transpose(1, 2))
        if self.variant == "improved":
            output["adjacent_logits"] = self.adjacency_head(relations).squeeze(-1).masked_fill(~valid, 0)
            output["head_logits"] = self.head_classifier(features).squeeze(-1).masked_fill(~mask, 0)
            output["tail_logits"] = self.tail_classifier(features).squeeze(-1).masked_fill(~mask, 0)
        output["pair_logits"] = differences.masked_fill(~valid, 0)
        return output


def _visible_number(text):
    for line in text.splitlines():
        match = _PAGE_NUMBER.fullmatch(line)
        if match:
            number = int(match[1])
            total = int(match[2]) if match[2] else None
            if number > 0 and (total is None or 0 < number <= total):
                return number, total
    return None, None


def training_loss(model, batch, weights=None, options=None):
    output = model(batch, options)
    return semantic_order_consistency_loss(output, batch["ranks"], weights, options)


def semantic_order_consistency_loss(output, ranks, weights=None, options=None):
    """Train pairwise order and semantic adjacency and penalize soft directed cycles.

    Baseline outputs contain the rank and pairwise heads. Improved outputs also
    expose a directional adjacency head that uses text boundaries and endpoint
    heads. Masks keep unavailable labels out of supervision.
    """
    weights, options = weights or {}, options or {}
    scores, logits = output["rank_scores"], output["pair_logits"]
    improved = "adjacent_logits" in output
    valid = output["page_mask"] & ranks.ge(0)
    if valid.any():
        lowest = ranks.masked_fill(~valid, torch.iinfo(ranks.dtype).max).min(dim=1, keepdim=True).values
        highest = ranks.masked_fill(~valid, -1).max(dim=1, keepdim=True).values
        # Exclude unlabeled pages before computing numeric targets.
        lowest = lowest.masked_fill(~valid.any(dim=1, keepdim=True), 0)
        shifted = ranks - lowest
        span = (highest - lowest).clamp_min(1)
        rank_loss = F.smooth_l1_loss(scores[valid].sigmoid(), (shifted / span)[valid].to(scores))
    else:
        rank_loss = scores.sum() * 0

    before = ranks[:, :, None] < ranks[:, None, :]
    known_pairs = valid[:, :, None] & valid[:, None, :] & ranks[:, :, None].ne(ranks[:, None, :])
    pair_loss = _masked_bce(logits, before, known_pairs)
    loss = weights.get("rank", 1.0) * rank_loss + weights.get("pairwise", 1.0) * pair_loss
    if improved and options.get("auxiliary_heads", True):
        adjacent = ranks[:, None, :] - ranks[:, :, None] == 1
        loss = loss + weights.get("adjacency", 0.3) * _masked_bce(
            output["adjacent_logits"], adjacent, known_pairs,
        )
        # Only supervise document endpoints when every real page has a rank.
        complete_labels = valid.eq(output["page_mask"]).all(dim=1, keepdim=True)
        endpoints = valid & complete_labels
        if endpoints.any():
            loss = loss + weights.get("head", 0.1) * _masked_bce(
                output["head_logits"], ranks.eq(lowest), endpoints,
            )
            loss = loss + weights.get("tail", 0.1) * _masked_bce(
                output["tail_logits"], ranks.eq(highest), endpoints,
            )
    if improved and options.get("consistency", True):
        # A directed cycle i→j→k→i violates transitivity. Sum over three
        # different pages without materializing a B × P × P × P tensor.
        mask = output["page_mask"]
        edges = mask[:, :, None] & mask[:, None, :]
        edges &= ~torch.eye(mask.size(1), device=mask.device, dtype=torch.bool)
        probability = logits.sigmoid().masked_fill(~edges, 0)
        cycle_mass = (torch.bmm(probability, probability) * probability.transpose(1, 2)).sum(dim=(1, 2))
        page_count = mask.sum(dim=1)
        triples = page_count * (page_count - 1) * (page_count - 2)
        consistency = cycle_mass.sum() / triples.sum().clamp_min(1)
        loss = loss + weights.get("consistency", 0.2) * consistency
    return loss


def _masked_bce(logits, targets, mask):
    if not mask.any():
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[mask], targets[mask].to(logits))


def _decode(pair_logits, rank_scores, beam_width, top_k, adjacency=None, endpoints=None):
    size = len(rank_scores)
    if size <= 1:
        return [(tuple(range(size)), float(size))]
    log_probabilities = F.logsigmoid(pair_logits).tolist()
    # The average directional log probability is comparable across document lengths.
    # A small rank term resolves near ties without overriding pair agreement.
    ranks = rank_scores.tolist()
    beam = [(0.0, 0.0, (), tuple(range(size)))]
    for position in range(size):
        expanded = []
        for pair_score, bonus_score, prefix, remaining in beam:
            for page in remaining:
                others = tuple(index for index in remaining if index != page)
                pair = pair_score + sum(log_probabilities[page][index] for index in others)
                bonus = bonus_score + 0.01 * (2 * position / (size - 1) - 1) * ranks[page]
                if adjacency is not None and prefix:
                    bonus += adjacency[prefix[-1]][page]
                if endpoints is not None:
                    if position == 0:
                        bonus += endpoints[0][page]
                    if not others:
                        bonus += endpoints[1][page]
                expanded.append((pair, bonus, prefix + (page,), others))
        beam = sorted(expanded, key=lambda item: -(item[0] + item[1]))[:beam_width]
    pair_count = size * (size - 1) / 2
    return [(prefix, math.exp(pair_score / pair_count)) for pair_score, _, prefix, _ in beam[:top_k]]


def _diagnostics(indices, texts, images, confidence, threshold, max_missing_pages):
    by_number = {}
    by_image = []
    missing_text = []
    suspicious_text = []
    declared_counts = set()
    for index in indices:
        text = unicodedata.normalize("NFC", texts[index]) if index < len(texts) else ""
        if not text.strip():
            missing_text.append(index)
        if "\ufffd" in text:
            suspicious_text.append(index)
        number, total = _visible_number(text)
        if number is not None:
            by_number.setdefault(number, []).append(index)
        if total is not None:
            declared_counts.add(total)
        for identical in by_image:
            if torch.equal(images[index], images[identical[0]]):
                identical.append(index)
                break
        else:
            by_image.append([index])
    duplicates = [group for group in by_image if len(group) > 1]
    repeated_numbers = sorted(number for number, group in by_number.items() if len(group) > 1)
    missing_pages = []
    estimated_missing_count = 0
    if by_number and len(declared_counts) <= 1:
        total = next(iter(declared_counts), max(by_number))
        unlabeled_count = len(indices) - sum(map(len, by_number.values()))
        if max(by_number) <= total:
            estimated_missing_count = max(0, total - len(by_number) - unlabeled_count)
            if total <= max_missing_pages and not unlabeled_count and estimated_missing_count:
                missing_pages = sorted(set(range(1, total + 1)).difference(by_number))
    return {
        "duplicates": duplicates,
        "repeated_visible_numbers": repeated_numbers,
        "missing_pages": missing_pages,
        "estimated_missing_count": estimated_missing_count,
        "missing_text": missing_text,
        "suspicious_text": suspicious_text,
        "contradictory_visible_totals": len(declared_counts) > 1,
        "low_confidence": confidence < threshold,
    }


@torch.no_grad()
def predict(model, batch, options=None):
    options = options or {}
    decoder = options.get("decoder", "beam" if model.variant == "improved" else "greedy")
    if decoder not in {"greedy", "beam"}:
        raise ValueError(f"Unknown page ordering decoder: {decoder}")
    top_k = int(options.get("top_k", 3))
    beam_width = 1 if decoder == "greedy" else int(options.get("beam_width", 8))
    if top_k < 1 or beam_width < 1:
        raise ValueError("top_k and beam_width must both be positive")

    output = model(batch, options)
    predictions = []
    text_rows = batch.get("texts", [[] for _ in output["page_mask"]])
    for document, (mask, pair_logits, scores, texts, images) in enumerate(zip(
        output["page_mask"], output["pair_logits"], output["rank_scores"],
        text_rows, batch["images"], strict=True,
    )):
        indices = mask.nonzero(as_tuple=True)[0]
        original_indices = indices.tolist()
        adjacency = endpoints = None
        if model.variant == "improved" and options.get("auxiliary_heads", True):
            adjacency_weight = options.get("adjacency_decode_weight", 0.2)
            endpoint_weight = options.get("endpoint_decode_weight", 0.1)
            adjacency = (adjacency_weight * F.logsigmoid(
                output["adjacent_logits"][document][indices][:, indices],
            )).tolist()
            endpoints = [
                (endpoint_weight * F.logsigmoid(output[key][document][indices])).tolist()
                for key in ("head_logits", "tail_logits")
            ]
        candidates = [
            {"permutation": [original_indices[position] for position in order],
             "confidence": confidence}
            for order, confidence in _decode(pair_logits[indices][:, indices].cpu(),
                                             scores[indices].cpu(), beam_width, top_k,
                                             adjacency, endpoints)
        ]
        best = candidates[0]
        flags = _diagnostics(
            original_indices, texts, images.cpu(), best["confidence"],
            options.get("low_confidence_threshold", 0.6), options.get("max_missing_pages", 10_000),
        )
        predictions.append(dict(best, candidates=candidates, flags=flags))
    return predictions
