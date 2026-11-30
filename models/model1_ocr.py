"""Trainable Vietnamese line recognition with CRNN-CTC or a visual Transformer."""

import math
import re
import string
import unicodedata

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from evaluation.ocr_metrics import diacritic_confusions, metrics, normalize

_TONES = "\u0300\u0301\u0303\u0309\u0323"
_VOWELS = "aăâeêioôơuưy"
_DEFAULT_ALPHABET = "".join(dict.fromkeys(
    string.ascii_letters + string.digits + string.punctuation + " Đđ–—…“”‘’°₫"
    + "".join(normalize(vowel + tone) for vowel in _VOWELS + _VOWELS.upper() for tone in ("", *_TONES))
))


def _factors(char):
    decomposition = unicodedata.normalize("NFD", char)
    shape = "".join(part for part in decomposition[1:] if part not in _TONES)
    tone = next((part for part in decomposition[1:] if part in _TONES), "")
    return decomposition[0], shape, tone


def _positions(size, channels, reference):
    coordinates = torch.arange(size, device=reference.device, dtype=torch.float32)
    frequency = torch.exp(
        torch.arange(0, channels, 2, device=reference.device, dtype=torch.float32) * (-math.log(10_000) / channels)
    )
    angles = coordinates[:, None] * frequency[None]
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :channels].to(reference.dtype)


class OCRModel(nn.Module):
    PAD, BOS, EOS, UNKNOWN = range(4)

    def __init__(self, variant="baseline", alphabet=None, hidden_size=64, num_heads=4, num_layers=1, gradient_checkpointing=False):
        super().__init__()
        if variant not in {"baseline", "improved"}:
            raise ValueError(f"Unknown OCR variant {variant!r}")
        if hidden_size < 4 or num_heads < 1 or hidden_size % num_heads or num_layers < 1:
            raise ValueError("OCR requires hidden_size >= 4 divisible by num_heads and num_layers >= 1")
        self.variant = variant
        self.gradient_checkpointing = gradient_checkpointing
        self.alphabet = normalize(_DEFAULT_ALPHABET if alphabet is None else "".join(alphabet))
        if not self.alphabet or len(set(self.alphabet)) != len(self.alphabet):
            raise ValueError("OCR alphabet must contain unique NFC characters")
        self.char_to_id = {char: i for i, char in enumerate(self.alphabet, start=4)}
        self.vocab_size = len(self.alphabet) + 4
        self.backbone = nn.Sequential(
            nn.Conv2d(3, hidden_size // 2, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_size // 2, hidden_size, 3, stride=(2, 1), padding=1),
            nn.GELU(),
        )
        self.output = nn.Linear(2 * hidden_size if variant == "baseline" else hidden_size, self.vocab_size)
        if variant == "baseline":
            self.sequence = nn.LSTM(hidden_size, hidden_size, num_layers=num_layers, batch_first=True, bidirectional=True)
        else:
            encoder = nn.TransformerEncoderLayer(hidden_size, num_heads, 2 * hidden_size, batch_first=True, dropout=0.1)
            decoder = nn.TransformerDecoderLayer(hidden_size, num_heads, 2 * hidden_size, batch_first=True, dropout=0.1)
            self.encoder = nn.TransformerEncoder(encoder, num_layers=num_layers, enable_nested_tensor=False)
            self.decoder = nn.TransformerDecoder(decoder, num_layers=num_layers)
            self.embedding = nn.Embedding(self.vocab_size, hidden_size, padding_idx=self.PAD)
            self.factor_heads = nn.ModuleDict()
            factors = zip(*(_factors(char) for char in self.alphabet), strict=True)
            for name, values in zip(("base", "shape", "tone"), factors, strict=True):
                classes = {value: i for i, value in enumerate(dict.fromkeys(values))}
                self.factor_heads[name] = nn.Linear(hidden_size, len(classes))
                self.register_buffer(
                    f"{name}_targets", torch.tensor([-100] * 4 + [classes[value] for value in values]), persistent=False,
                )

    def encode_text(self, text):
        return [self.char_to_id.get(char, self.UNKNOWN) for char in normalize(text)]

    def decode_text(self, ids):
        return normalize("".join("�" if index == self.UNKNOWN else self.alphabet[index - 4] for index in ids if index >= 3))

    def _visual_features(self, images, widths):
        widths = widths.to(device=images.device, dtype=torch.long)
        if widths.shape != (images.shape[0],) or bool(((widths < 1) | (widths > images.shape[-1])).any()):
            raise ValueError("OCR widths must give one valid pixel width for each image")
        pixels = torch.arange(images.shape[-1], device=images.device)
        images = images.masked_fill((pixels[None] >= widths[:, None])[:, None, None, :], 0)
        lengths = (widths + 1) // 2
        features = self.backbone[1](self.backbone[0](images))
        columns = torch.arange(features.size(-1), device=images.device)
        # A second convolution must see zeros outside each sample's feature map.
        features = features.masked_fill((columns[None] >= lengths[:, None])[:, None, None, :], 0)
        return self.backbone[3](self.backbone[2](features)), lengths

    def _memory(self, features, lengths):
        batch, channels, height, width = features.shape
        row_channels = channels // 2
        row = F.pad(_positions(height, row_channels, features), (0, channels - row_channels))
        column = F.pad(_positions(width, channels - row_channels, features), (row_channels, 0))
        positions = row[:, None] + column[None]
        sequence = features.permute(0, 2, 3, 1) + positions
        columns = torch.arange(width, device=features.device) >= lengths[:, None]
        mask = columns[:, None, :].expand(batch, height, width).reshape(batch, height * width)
        if self.training and self.gradient_checkpointing:
            encoded = checkpoint(self.encoder, sequence.flatten(1, 2), src_key_padding_mask=mask, use_reentrant=False)
        else:
            encoded = self.encoder(sequence.flatten(1, 2), src_key_padding_mask=mask)
        return encoded, mask

    def _decode(self, tokens, memory, memory_mask, return_factors=False):
        embeddings = self.embedding(tokens)
        embedded = embeddings + _positions(tokens.size(1), embeddings.size(-1), embeddings)
        causal = torch.ones(tokens.size(1), tokens.size(1), dtype=torch.bool, device=tokens.device).triu(1)
        masks = {"tgt_mask": causal, "tgt_key_padding_mask": tokens.eq(self.PAD), "memory_key_padding_mask": memory_mask}
        if self.training and self.gradient_checkpointing:
            decoded = checkpoint(self.decoder, embedded, memory, **masks, use_reentrant=False)
        else:
            decoded = self.decoder(embedded, memory, **masks)
        logits = self.output(decoded)
        if return_factors:
            return logits, {name: head(decoded) for name, head in self.factor_heads.items()}
        return logits

    def forward(self, images, widths, tokens=None, *, return_factors=False):
        features, lengths = self._visual_features(images, widths)
        if self.variant == "baseline":
            sequence = features.mean(dim=2).transpose(1, 2)
            packed = pack_padded_sequence(sequence, lengths.cpu(), batch_first=True, enforce_sorted=False)
            encoded, _ = self.sequence(packed)
            encoded, _ = pad_packed_sequence(encoded, batch_first=True, total_length=sequence.size(1))
            return self.output(encoded)
        if tokens is None:
            raise ValueError("Transformer OCR forward requires decoder tokens")
        return self._decode(tokens, *self._memory(features, lengths), return_factors=return_factors)


def vietnamese_diacritic_aware_loss(logits, targets, model, weights=None, factor_logits=None):
    """Minimize character and auxiliary base, shape and tone cross-entropies."""
    weights = weights or {}
    valid = targets.ne(model.PAD)
    if not valid.any():
        return logits.sum() * 0
    ids = targets[valid]
    loss = F.cross_entropy(logits[valid], ids) * weights.get("recognition", 1.0)
    glyphs = targets.ge(4)
    factor_weight = weights.get("diacritic", 0.25)
    if factor_logits and factor_weight and glyphs.any():
        glyph_ids = targets[glyphs]
        for name, predictions in factor_logits.items():
            labels = getattr(model, f"{name}_targets")[glyph_ids]
            loss = loss + factor_weight * weights.get(name, 1.0) * F.cross_entropy(predictions[glyphs], labels)
    return loss


def training_loss(model, batch, weights=None, options=None):
    images, widths = batch["images"], batch["widths"]
    encoded = [model.encode_text(text) for text in batch["texts"]]
    if not encoded or len(encoded) != images.shape[0]:
        raise ValueError("OCR training requires one transcript for each image in a nonempty batch")
    if model.variant == "baseline":
        logits = model(images, widths)
        lengths = (widths.to(dtype=torch.long) + 1) // 2
        required = [len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) for ids in encoded]
        if any(minimum > available for minimum, available in zip(required, lengths.tolist(), strict=True)):
            raise ValueError("OCR line is too narrow for its CTC transcript, including repeat separators")
        targets = torch.tensor([index for ids in encoded for index in ids], device=images.device, dtype=torch.long)
        target_lengths = torch.tensor([len(ids) for ids in encoded], dtype=torch.long)
        logits = _mask_special(logits, (model.BOS, model.EOS))
        loss = F.ctc_loss(logits.log_softmax(-1).transpose(0, 1), targets, lengths.cpu(), target_lengths)
        return loss * (weights or {}).get("recognition", 1.0)
    decoder_inputs = pad_sequence([torch.tensor([model.BOS, *ids]) for ids in encoded], batch_first=True)
    targets = pad_sequence([torch.tensor([*ids, model.EOS]) for ids in encoded], batch_first=True)
    use_factors = bool((weights or {}).get("diacritic", 0.25))
    output = model(images, widths, decoder_inputs.to(images.device), return_factors=use_factors)
    logits, factors = output if use_factors else (output, None)
    return vietnamese_diacritic_aware_loss(logits, targets.to(images.device), model, weights, factors)


def _mask_special(logits, ids):
    logits = logits.clone()
    logits[..., list(ids)] = torch.finfo(logits.dtype).min
    return logits


def _hypothesis(model, ids, score, length):
    return {"text": model.decode_text(ids), "confidence": math.exp(score / max(1, length))}


def _ctc_hypotheses(model, logits, lengths):
    distribution = _mask_special(logits, (model.BOS, model.EOS)).log_softmax(dim=-1)
    scores, indices = distribution.max(dim=-1)
    for ids, confidence, length in zip(indices.tolist(), scores.tolist(), lengths.tolist(), strict=True):
        collapsed = [index for step, index in enumerate(ids[:length])
                     if index != model.PAD and (step == 0 or ids[step - 1] != index)]
        yield [_hypothesis(model, collapsed, sum(confidence[:length]), length)]


def _transformer_hypotheses(model, memory, mask, max_length, beam_size):
    beams = [((model.BOS,), 0.0)]
    for _ in range(max_length):
        active = [(sequence, score) for sequence, score in beams if sequence[-1] != model.EOS]
        if not active:
            break
        sequences, previous_scores = zip(*active, strict=True)
        inputs = torch.tensor(sequences, device=memory.device)
        logits = model._decode(inputs, memory.expand(len(active), -1, -1), mask.expand(len(active), -1))
        logits = _mask_special(logits[:, -1], (model.PAD, model.BOS))
        scores, ids = logits.log_softmax(dim=-1).topk(min(beam_size, model.vocab_size - 2), dim=-1)
        candidates = [(sequence, score) for sequence, score in beams if sequence[-1] == model.EOS]
        for sequence, previous, extensions, indices in zip(sequences, previous_scores, scores.tolist(), ids.tolist(), strict=True):
            candidates.extend(((*sequence, index), previous + score) for index, score in zip(indices, extensions, strict=True))
        beams = sorted(candidates, key=lambda item: item[1] / (len(item[0]) - 1), reverse=True)[:beam_size]
    unique = {}
    for ids, score in beams:
        hypothesis = _hypothesis(model, ids[1:], score, len(ids) - 1)
        unique.setdefault(hypothesis["text"], hypothesis)
    return list(unique.values())


_PROTECTED = re.compile(r"\S*\d\S*|https?://\S+|\S+@\S+|\w+")


def _protected_tokens(text):
    return [token for token in _PROTECTED.findall(text)
            if token[0].isupper() or any(char.isdigit() for char in token)
            or "@" in token or token.startswith(("http://", "https://"))]


def _rerank(hypotheses, options):
    """Use local context only on nearly tied candidates with matching protected tokens."""
    scorer = options.get("context_scorer")
    if scorer is None or len(hypotheses) < 2:
        return hypotheses
    top = hypotheses[0]
    if top["confidence"] >= float(options.get("context_confidence_threshold", 0.8)):
        return hypotheses
    protected = _protected_tokens(top["text"])
    margin = float(options.get("context_margin", 0.05))
    choices = [
        item for item in hypotheses
        if top["confidence"] - item["confidence"] <= margin and _protected_tokens(item["text"]) == protected
    ]
    if len(choices) < 2:
        return hypotheses
    try:
        scores = [float(scorer(item["text"])) for item in choices]
    except (RuntimeError, TypeError, ValueError):
        return hypotheses
    if not all(math.isfinite(score) for score in scores):
        return hypotheses
    best = choices[max(range(len(scores)), key=scores.__getitem__)]
    return [best, *(item for item in hypotheses if item is not best)]


@torch.inference_mode()
def predict(model, batch, options=None):
    options = options or {}
    max_length = int(options.get("max_length", 32))
    beam_size = int(options.get("beam_size", 1))
    if max_length < 1 or beam_size < 1:
        raise ValueError("OCR max_length and beam_size must be positive")
    was_training = model.training
    model.eval()
    try:
        images, widths = batch["images"], batch["widths"]
        if model.variant == "baseline":
            hypotheses = _ctc_hypotheses(model, model(images, widths), (widths.to(dtype=torch.long) + 1) // 2)
        else:
            memory, masks = model._memory(*model._visual_features(images, widths))
            hypotheses = (
                _transformer_hypotheses(model, item[None], mask[None], max_length, beam_size)
                for item, mask in zip(memory, masks, strict=True)
            )
        results = []
        for candidates in hypotheses:
            ranked = _rerank(candidates, options)
            results.append({**ranked[0], "hypotheses": ranked})
        return results
    finally:
        model.train(was_training)
