"""Select fusion priors only from validation documents with scored candidates."""
from itertools import product
import json
from pathlib import Path

from fusion.adaptive_fusion import STAGES, adaptive_weights, calibrate


def optimize(samples, grid=(.5, 1, 2)):
    if not samples or any(row.get("split") != "val" for row in samples):
        raise ValueError("fusion tuning requires a nonempty validation-only manifest")
    groups = [row["group_id"] for row in samples]
    if len(set(groups)) != len(groups):
        raise ValueError("fusion validation requires one record per independent document")
    if not grid or any(value <= 0 for value in grid):
        raise ValueError("fusion grid values must be positive")
    if len(set(grid)) > 20:
        raise ValueError("fusion grid is too large for exhaustive search")
    for row in samples:
        if not row["candidates"] or any(not 0 <= c["quality"] <= 1 for c in row["candidates"]):
            raise ValueError("each document must supply candidates with normalized reference quality")
        for candidate in row["candidates"]:
            if set(candidate["confidence"]) != set(STAGES):
                raise ValueError("candidate requires all three stage confidences")
    calibration = [candidate for row in samples for candidate in row["candidates"]
                   if "stage_quality" in candidate]
    if calibration and any(set(c["stage_quality"]) != set(STAGES) or
                           not all(0 <= c["stage_quality"][key] <= 1 for key in STAGES)
                           for c in calibration):
        raise ValueError("stage_quality requires a normalized target for every stage")
    temperatures = [min((.5, 1.0, 2.0, 4.0), key=lambda temperature: sum(
                        (calibrate(c["confidence"][key], temperature) - c["stage_quality"][key]) ** 2
                        for c in calibration
                    )) if calibration else 1.0 for key in STAGES]
    candidates_by_document = [
        [{**candidate, "confidence": {key: calibrate(candidate["confidence"][key], temperature)
                                       for key, temperature in zip(STAGES, temperatures, strict=True)}}
         for candidate in row["candidates"]]
        for row in samples
    ]
    best = None
    for priors in product(grid, repeat=3):
        quality = 0
        for candidates in candidates_by_document:
            weights = adaptive_weights([max(c["confidence"][key] for c in candidates) for key in STAGES], priors)
            selected = max(candidates, key=lambda c: sum(w * c["confidence"][k] for w, k in zip(weights, STAGES, strict=True)))
            quality += selected["quality"]
        result = quality / len(samples)
        if best is None or result > best[0]:
            best = result, priors
    return {"validation_quality": best[0], "priors": list(best[1]), "document_count": len(samples),
            "search": "grid", "split": "val", "temperatures": temperatures,
            "calibration_candidates": len(calibration)}


def load_samples(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
