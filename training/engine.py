"""Shared train/evaluation runner for the three independently checkpointed tasks."""
import argparse
import csv
from importlib import import_module
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
import yaml

from training.batches import make_loader, to_device


TASK_MODELS = {"ocr": ("model1_ocr", "OCRModel"), "layout": ("model2_layout", "LayoutModel"),
               "order": ("model3_order", "OrderModel")}


def model_api(task):
    module, name = TASK_MODELS[task]
    api = import_module(f"models.{module}")
    return api, getattr(api, name)


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def hardware(device=None, profile=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable to PyTorch")
    memory = torch.cuda.get_device_properties(device).total_memory if device.startswith("cuda") else 0
    return torch.device(device), profile or ("balanced" if memory >= 10 * 1024 ** 3 else "lite")


def load_artifact(path, task):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{task} checkpoint missing: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("task") != task:
        raise ValueError(f"{path} is not an independent {task} checkpoint")
    return state


def load_model(task, path, device="cpu"):
    state = load_artifact(path, task)
    api, constructor = model_api(task)
    model = constructor(state["variant"], **state["model_config"])
    model.load_state_dict(state["model"])
    return api, model.to(device).eval(), state


def warm_start(model, path, backbone=False):
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = data.get("model", data)
    if backbone:
        target = model.backbone
        if any(key.startswith("backbone.") for key in state):
            state = {key.removeprefix("backbone."): value for key, value in state.items() if key.startswith("backbone.")}
    else:
        target = model
    own = target.state_dict()
    compatible = {key: value for key, value in state.items()
                  if key in own and isinstance(value, torch.Tensor) and value.shape == own[key].shape}
    if not compatible:
        raise ValueError("pretrained file has no parameters compatible with this target")
    target.load_state_dict(compatible, strict=False)
    return len(compatible)


def save_checkpoint(payload, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(payload, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _layout_overlays(batch, predictions, directory, sequence):
    from PIL import Image, ImageDraw

    directory.mkdir(parents=True, exist_ok=True)
    for index, (tensor, target, items) in enumerate(zip(batch["images"], batch["targets"], predictions, strict=True)):
        image = Image.fromarray((tensor.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8))
        draw = ImageDraw.Draw(image)
        scale = [image.width, image.height, image.width, image.height]
        for boxes, color in ((target["boxes"].tolist(), "#146B35"),
                             ([item["box"] for item in items], "#A50D2D")):
            for box in boxes:
                draw.rectangle(tuple(x * factor for x, factor in zip(box, scale, strict=True)), outline=color, width=2)
        image.save(directory / f"layout-{sequence + index:05d}.png")


@torch.no_grad()
def evaluate(task, api, model, loader, device, options, weights, limit=None, overlays=None):
    model.eval()
    collected, predictions, losses, latency = {}, [], [], []
    iterable = islice(loader, limit) if limit is not None else loader
    for cpu in iterable:
        batch = to_device(cpu, device)
        value = api.training_loss(model, batch, weights, options)
        if not torch.isfinite(value):
            raise ValueError(f"non-finite {task} evaluation loss")
        losses.append(float(value))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        examples = api.predict(model, batch, options)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        latency.append(perf_counter() - start)
        if overlays is not None:
            _layout_overlays(cpu, examples, overlays, len(predictions))
        predictions.extend(examples)
        keys = {"ocr": ("texts", "handwritten"), "layout": ("targets",), "order": ("ranks", "page_mask")}[task]
        for key in keys:
            collected.setdefault(key, []).extend(cpu[key])
    if not predictions:
        raise ValueError("evaluation received no examples")
    if task == "order":
        for key in ("ranks", "page_mask"):
            collected[key] = torch.nn.utils.rnn.pad_sequence(
                collected[key], batch_first=True, padding_value=-1 if key == "ranks" else False
            )
    metrics = api.metrics(predictions, collected)
    metrics.update(loss=sum(losses) / len(losses), inference_ms_per_sample=sum(latency) * 1000 / len(predictions),
                   parameter_count=sum(parameter.numel() for parameter in model.parameters()), samples=len(predictions))
    if device.type == "cuda":
        metrics["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024 ** 2
    if task == "ocr":
        from evaluation.ocr_metrics import character_confusions, diacritic_confusions
        metrics["character_confusions"] = character_confusions(predictions, collected)
        metrics["diacritic_confusions"] = diacritic_confusions(predictions, collected)
    return metrics


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_metrics(out, history):
    _write_json(out / "metrics.json", history)
    rows = [{key: value for key, value in row.items() if isinstance(value, (int, float, str))} for row in history]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _settings(task, args):
    config = read_config(args.config)
    device, profile = hardware(args.device, args.profile)
    profile_settings = read_config(Path(__file__).resolve().parents[1] / "configs/profiles.yaml")[profile]
    settings = {**profile_settings, **config.get("training", {})}
    for key in ("batch_size", "epochs", "steps", "workers", "seed"):
        if getattr(args, key, None) is not None:
            settings[key] = getattr(args, key)
    if device.type == "cpu":
        torch.set_num_threads(settings.get("cpu_threads", 2))
    return config, settings, device, profile


def train(task, args):
    config, settings, device, profile = _settings(task, args)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    manifest = args.manifest or config["manifest"]
    with Path(manifest).open("rb") as source:
        manifest_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    train_loader = make_loader(task, manifest, "train", settings, settings["workers"], seed)
    val_loader = make_loader(task, manifest, "val", settings, settings["workers"], seed)
    api, constructor = model_api(task)
    model_cfg = config.get("model", {})
    model = constructor(args.variant, **model_cfg).to(device)
    frozen = args.freeze_backbone or settings.get("freeze_backbone", False)
    if frozen:
        model.backbone.requires_grad_(False)
    if args.pretrained:
        print(f"Initialized {warm_start(model, args.pretrained, args.backbone_only)} compatible tensors")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=1)
    amp = device.type == "cuda" and settings.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out = Path(args.out) if args.out else Path("checkpoints") / task / args.variant
    out.mkdir(parents=True, exist_ok=True)
    history = []
    first, best, stale = 0, math.inf, 0
    if args.resume:
        state = load_artifact(args.resume, task)
        if state["variant"] != args.variant or state["model_config"] != model_cfg or state.get("frozen") != frozen:
            raise ValueError("resume requires the checkpoint's variant, model config and freeze mode")
        if state.get("manifest_sha256") != manifest_sha256:
            raise ValueError("resume requires the exact original split manifest; start a new run to change datasets")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") and amp:
            scaler.load_state_dict(state["scaler"])
        first, best, stale, history = state["epoch"] + 1, state["best_loss"], state["stale"], state["history"]
        if "rng" in state:
            torch.random.set_rng_state(state["rng"])
        if device.type == "cuda" and state.get("cuda_rng"):
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    elif (out / "latest.pt").exists():
        raise FileExistsError(f"{out}/latest.pt exists; use --resume or pick another --out")
    if first >= settings["epochs"]:
        raise ValueError("increase --epochs to resume beyond the saved epoch")
    options, weights = config.get("options", {}), config.get("loss", {})
    steps = settings.get("steps")
    count = min(len(train_loader), steps) if steps is not None else len(train_loader)
    accum = settings["grad_accum"]
    if count <= 0 or accum <= 0:
        raise ValueError("nonempty training batches and positive grad_accum required")
    from torch.utils.tensorboard import SummaryWriter

    with SummaryWriter(log_dir=out / "tensorboard") as writer:
        for epoch in range(first, settings["epochs"]):
            train_loader.generator.manual_seed(seed + epoch)
            model.train()
            if frozen:
                model.backbone.eval()
            optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for step, data in enumerate(islice(train_loader, count)):
                window = min(accum, count - (step // accum) * accum)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    loss = api.training_loss(model, to_device(data, device), weights, options)
                if not torch.isfinite(loss):
                    raise ValueError(f"non-finite {task} training loss at epoch {epoch} step {step}")
                total += float(loss.detach())
                scaler.scale(loss / window).backward()
                if (step + 1) % accum == 0 or step + 1 == count:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"], error_if_nonfinite=not amp)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            metrics = evaluate(task, api, model, val_loader, device, options, weights, steps)
            scheduler.step(metrics["loss"])
            improved = metrics["loss"] < best
            best, stale = (metrics["loss"], 0) if improved else (best, stale + 1)
            row = dict(metrics, train_loss=total / count, epoch=epoch + 1, lr=optimizer.param_groups[0]["lr"])
            history.append(row)
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    writer.add_scalar(key, value, epoch + 1)
            source_synthetic = any(record.get("synthetic", False) for record in train_loader.dataset + val_loader.dataset)
            payload = {"task": task, "variant": args.variant, "model_config": model_cfg, "config": config,
                       "settings": settings, "profile": profile, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                       "best_loss": best, "stale": stale, "history": history, "metrics": metrics, "frozen": frozen,
                       "alphabet": getattr(model, "alphabet", None), "synthetic": source_synthetic,
                       "manifest_sha256": manifest_sha256,
                       "styles_supervised": task == "layout" and weights.get("style", 1.) > 0 and any(
                           region.get("styles") is not None for row in train_loader.dataset for region in row["regions"]
                       ),
                       "rng": torch.random.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
            save_checkpoint(payload, out / "latest.pt")
            if improved:
                save_checkpoint(payload, out / "best.pt")
            _write_metrics(out, history)
            print(json.dumps({"task": task, "variant": args.variant, "device": str(device), **row}, ensure_ascii=False))
            if stale >= settings["patience"]:
                break


def run_evaluation(task, args):
    config, settings, device, _ = _settings(task, args)
    api, model, state = load_model(task, args.checkpoint, device)
    if args.variant is not None and state["variant"] != args.variant:
        raise ValueError("requested evaluation variant differs from checkpoint")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    loader = make_loader(task, args.manifest or config["manifest"], args.split, settings, settings["workers"], settings["seed"])
    options = config.get("options", {}).copy()
    context = {"context_attempts": 0, "context_successes": 0}
    if args.context_endpoint:
        if task != "ocr" or not args.context_model:
            raise ValueError("context scoring requires OCR and --context-model")
        from fusion.local_ai_evaluator import score_candidates

        def context_score(text):
            context["context_attempts"] += 1
            values = score_candidates(args.context_endpoint, [text], args.context_model)
            context["context_successes"] += int(values is not None)
            return values[0] if values is not None else 0.0

        options["context_scorer"] = context_score
        options["beam_size"] = max(2, options.get("beam_size", 1))
    if args.overlays is not None and task != "layout":
        raise ValueError("--overlays is only available for layout evaluation")
    result = evaluate(task, api, model, loader, device, options, config.get("loss", {}), args.steps, args.overlays)
    result.update(task=task, variant=state["variant"], split=args.split, device=str(device),
                  synthetic=all(row.get("synthetic", False) for row in loader.dataset))
    if args.context_endpoint:
        result.update(context)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(path, result)
    print(json.dumps(result, ensure_ascii=False))


def cli(task, evaluation=False):
    parser = argparse.ArgumentParser(description=f"{'Evaluate' if evaluation else 'Train'} the independent {task} model")
    parser.add_argument("--config", default=f"configs/{task}.yaml")
    parser.add_argument("--variant", choices=("baseline", "improved"), default=None if evaluation else "improved")
    parser.add_argument("--manifest")
    parser.add_argument("--device")
    parser.add_argument("--profile", choices=("lite", "balanced", "research"))
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out")
    if evaluation:
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--context-endpoint")
        parser.add_argument("--context-model")
        parser.add_argument("--overlays", type=Path, help="Layout overlay directory (green truth, red detections)")
        parser.add_argument("--split", choices=("train", "val", "test"), default="test")
        run_evaluation(task, parser.parse_args())
    else:
        init = parser.add_mutually_exclusive_group()
        init.add_argument("--resume")
        init.add_argument("--pretrained")
        parser.add_argument("--backbone-only", action="store_true")
        parser.add_argument("--freeze-backbone", action="store_true")
        parser.add_argument("--epochs", type=int)
        train(task, parser.parse_args())
