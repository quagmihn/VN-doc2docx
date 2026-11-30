"""Evaluate an optional local TrOCR snapshot as an external comparison."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from data.dataset_loaders import load_records
from data.preprocessing import load_image
from evaluation.ocr_metrics import metrics, character_confusions
from training.engine import hardware


def evaluate_snapshot(model_dir, manifest, split, batch_size, device, max_tokens=96):
    if not Path(model_dir).is_dir():
        raise FileNotFoundError("TrOCR requires a compatible local snapshot directory")
    if batch_size < 1 or max_tokens < 1:
        raise ValueError("batch size and token limit must be positive")
    try:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    except ImportError as exc:
        raise RuntimeError("install the optional transformers==4.55.4 dependency") from exc
    device, _ = hardware(device)
    model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).to(device).eval()
    processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=False)
    rows = load_records(manifest, "ocr", split)
    predictions = []
    elapsed = 0.
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            images = [load_image(row["image"]) for row in rows[start:start + batch_size]]
            pixels = processor(images=images, return_tensors="pt").pixel_values.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = perf_counter()
            ids = model.generate(pixels, max_new_tokens=max_tokens)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed += perf_counter() - begin
            predictions.extend({"text": string} for string in processor.batch_decode(ids, skip_special_tokens=True))
    reference = {"texts": [row["text"] for row in rows], "handwritten": [row.get("handwritten", False) for row in rows]}
    return {**metrics(predictions, reference), "model": "trocr-local", "split": split,
            "parameter_count": sum(p.numel() for p in model.parameters()), "inference_ms_per_sample": elapsed * 1000 / len(rows),
            "character_confusions": character_confusions(predictions, reference),
            "synthetic": all(row.get("synthetic", False) for row in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    output = json.dumps(evaluate_snapshot(options.model_dir, options.manifest, options.split,
                                          options.batch_size, options.device, options.max_tokens), ensure_ascii=False, indent=2)
    print(output)
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(output + "\n", encoding="utf-8")
