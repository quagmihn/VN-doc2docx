"""Calibrate scores and reconcile candidate predictions at task level."""
import math


STAGES = ("ocr", "layout", "order")


def calibrate(confidence, temperature=1.0):
    if not 0 < temperature or not 0 <= confidence <= 1 or not math.isfinite(temperature):
        raise ValueError("confidence must be in [0,1] and temperature positive")
    score = min(max(confidence, 1e-6), 1 - 1e-6)
    logit = math.log(score / (1 - score)) / temperature
    return math.exp(min(0, logit)) / (1 + math.exp(-abs(logit)))


def adaptive_weights(confidences, priors=(1, 1, 1), strength=1.0):
    if len(confidences) != len(STAGES) or len(priors) != len(STAGES):
        raise ValueError("one confidence and prior per stage required")
    if not math.isfinite(strength) or not all(math.isfinite(prior) and prior > 0 for prior in priors):
        raise ValueError("strength must be finite and fusion priors must be finite and positive")
    if not all(0 <= item <= 1 for item in confidences):
        raise ValueError("confidences must be in [0,1]")
    logits = [math.log(prior) + strength * confidence for prior, confidence in zip(priors, confidences, strict=True)]
    shifted = [math.exp(value - max(logits)) for value in logits]
    return [value / sum(shifted) for value in shifted]


def reconcile(candidates, field, temperature=1, score_bias=None):
    scored = []
    for i, candidate in enumerate(candidates):
        bias = 0 if score_bias is None else score_bias[i]
        confidence = calibrate(candidate["confidence"], temperature)
        scored.append((confidence + bias, {field: candidate[field], "confidence": confidence}))
    return [item for _, item in sorted(scored, key=lambda row: row[0], reverse=True)]


def reconstruction_score(components, weights):
    if set(components) != set(weights) or not components:
        raise ValueError("component and weight keys must match")
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("objective requires nonnegative weights with positive sum")
    if any(not 0 <= value <= 1 for value in components.values()):
        raise ValueError("objective components must be normalized to [0,1]")
    return sum(components[key] * weights[key] for key in weights) / sum(weights.values())
