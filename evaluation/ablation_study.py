"""Run explicit ablation evaluations and report the status of every planned case."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from evaluation.eval_system import evaluate, read_document


CASES = {
    "A1": ("CRNN", "Independent OCR baseline checkpoint."),
    "A2": ("CNN-Transformer with cross-entropy", "Improved OCR checkpoint trained with loss.diacritic=0."),
    "A3": ("Diacritic-aware OCR", "Improved OCR checkpoint trained with positive loss.diacritic."),
    "A4": ("Conservative context reranking", "Use the A3 checkpoint with an explicit context scorer and beam_size>1."),
    "B1": ("Baseline layout detector", "Independent layout baseline checkpoint."),
    "B2": ("FPN and Transformer relations", "Enabled relations; no structure, style or font supervision."),
    "B3": ("Structure consistency", "Add containment; leave order, style and font supervision disabled."),
    "B4": ("Style and reading order supervision", "Enable the reading order term and style and font supervision."),
    "C1": ("Text-only page order", "use_text=true; use_visual=false; use_layout=false; consistency=false."),
    "C2": ("Visual-only page order", "use_visual=true; use_text=false; use_layout=false; consistency=false."),
    "C3": ("Multimodal order without transitivity", "All modalities enabled; consistency=false."),
    "C4": ("Multimodal order with transitivity", "All modalities and consistency enabled."),
    "D1": ("Sequential without fusion", "Use the independent predictions before fusion reranking."),
    "D2": ("Fixed fusion", "Use fixed priors chosen before evaluation."),
    "D3": ("Validation-optimized fusion", "Record the validation fit and freeze the priors before evaluating on test."),
    "D4": ("Adaptive fusion", "Freeze calibration and gating before evaluation."),
    "D5": ("Adaptive fusion with local AI", "Provide local model version, options and candidate scores."),
    "E1": ("Blur", "Record blur kernel, severity and clean counterpart."),
    "E2": ("Noise", "Record type, severity, seed and clean counterpart."),
    "E3": ("Rotation", "Record angle, resampling and clean counterpart."),
    "E4": ("Perspective", "Record transform and clean counterpart."),
    "E5": ("Low light", "Record intensity transform and clean counterpart."),
    "E6": ("Missing page numbers", "Record which numbers were removed and preserve page identity."),
    "E7": ("Shuffled pages", "Record permutation, seed and stable page identity."),
    "E8": ("OCR errors", "Record corruption operator, severity, seed and injection stage."),
    "E9": ("Mixed print and handwriting", "Record script annotations and report both subgroups."),
}
TASKS = {"A": "ocr", "B": "layout", "C": "order"}
DISPLAY = {"A": "cer", "B": "map50_95", "C": "exact_sequence_match", "D": "score", "E": "score"}
MODEL_FIELDS = {"checkpoint", "manifest", "config", "device", "profile", "batch_size", "steps",
                "workers", "seed", "split", "context_endpoint", "context_model"}
SYSTEM_FIELDS = {"reference", "prediction", "reference_render", "prediction_render", "weights", "pipeline"}
PIPELINE_FIELDS = {"images", "checkpoints", "config", "device", "allow_synthetic_checkpoints",
                   "fusion_weights", "local_ai"}
FUSION_CASES = {"D1": "sequential", "D2": "fixed", "D3": "fixed", "D4": "adaptive", "D5": "adaptive"}


def _fingerprint(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Expected a local file: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "sha256": digest}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _flatten(value, prefix=""):
    result = {}
    for key, item in value.items():
        name = prefix + key
        if isinstance(item, dict):
            result.update(_flatten(item, name + "."))
        elif item is None or isinstance(item, (str, int, float, bool)):
            result[name] = item
    return result


def _check_model_recipe(id_, training_config, evaluation_config, model):
    loss = training_config.get("loss", {})
    trained_options = training_config.get("options", {})
    eval_options = evaluation_config.get("options", {})
    if id_ in {"A2", "A3", "A4"}:
        enabled = loss.get("diacritic", 0.25) > 0
        if enabled != (id_ != "A2"):
            raise ValueError(f"Checkpoint diacritic loss does not match {id_}")
        if id_ == "A4" and eval_options.get("beam_size", 1) < 2:
            raise ValueError("A4 requires explicit beam_size >= 2; compare A3 at the same beam size")
    if id_ in {"B2", "B3", "B4"}:
        structure = loss.get("structure", 1) > 0
        style = (loss.get("style", 1) > 0, loss.get("font", 1) > 0)
        order = structure and loss.get("reading_order_multiplier", 1) > 0
        supervised_style = id_ == "B4"
        if (not model.get("use_relations", True) or structure != (id_ != "B2")
                or style != (supervised_style, supervised_style) or order != (id_ == "B4")):
            raise ValueError(f"Checkpoint layout supervision does not match {id_}")
    if id_[0] == "C":
        modalities = {
            "use_text": id_ != "C2", "use_visual": id_ != "C1", "use_layout": id_ in {"C3", "C4"}
        }
        for key, value in modalities.items():
            if trained_options.get(key, True) != value or eval_options.get(key, True) != value:
                raise ValueError(f"{id_} requires {key}={value} in training and evaluation")
        consistency = trained_options.get("consistency", True) and loss.get("consistency", 0.2) > 0
        if consistency != (id_ == "C4"):
            raise ValueError(f"Checkpoint transitivity loss does not match {id_}")


def _run_model(id_, spec, out_dir):
    from training.engine import load_artifact, read_config

    if id_[0] not in TASKS:
        raise ValueError("Use a system evaluation or imported metrics for this case")
    missing = {"checkpoint", "manifest", "config"} - spec.keys()
    unknown = spec.keys() - MODEL_FIELDS
    if missing or unknown:
        raise ValueError(f"Model evaluation fields missing {sorted(missing)}, unknown {sorted(unknown)}")
    context = {key for key in ("context_endpoint", "context_model") if spec.get(key)}
    if (id_ == "A4" and len(context) != 2) or (id_ != "A4" and context):
        raise ValueError("Only A4 uses context scoring and it requires both endpoint and model")
    task = TASKS[id_[0]]
    variant = "baseline" if id_ in {"A1", "B1"} else "improved"
    destination = out_dir / f"{id_}.metrics.json"
    args = {"variant": variant, "split": "test", "seed": 42, **spec, "out": str(destination)}
    command = [sys.executable, "-m", f"evaluation.eval_{task}"]
    for key, value in args.items():
        command.extend(("--" + key.replace("_", "-"), str(value)))
    evidence = {key: _fingerprint(spec[key]) for key in ("manifest", "checkpoint", "config")}
    evidence["command"] = command
    evidence["cwd"] = str(Path.cwd())
    state = load_artifact(spec["checkpoint"], task)
    _check_model_recipe(id_, state.get("config", {}), read_config(spec["config"]), state["model_config"])
    evidence["checkpoint_synthetic"] = state.get("synthetic")
    del state
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        tail = (result.stderr or result.stdout).strip().splitlines()
        raise ValueError(tail[-1] if tail else f"Evaluator exit code {result.returncode}")
    metrics = _json(destination)
    if evidence["checkpoint_synthetic"] is True:
        metrics["synthetic"] = True
    return metrics, evidence


def _reconstruct_case(id_, spec, out_dir, render):
    from exporters.pdf_exporter import export_pdf
    from pipeline import reconstruct
    from training.engine import read_config

    if spec.keys() - PIPELINE_FIELDS or not {"images", "checkpoints", "config"} <= spec.keys():
        raise ValueError("Pipeline evaluation requires images, checkpoints and a config")
    if id_ == "E8":
        raise ValueError("E8 requires predictions produced with an explicit OCR corruption stage")
    if not isinstance(spec["images"], list) or not spec["images"]:
        raise ValueError("images must list the input pages in ingestion order")
    if set(spec["checkpoints"]) != set(TASKS.values()):
        raise ValueError("Supply one checkpoint for each independent model")
    if id_ in FUSION_CASES:
        mode = read_config(spec["config"]).get("fusion", {}).get("mode", "adaptive")
        if mode != FUSION_CASES[id_]:
            raise ValueError(f"{id_} requires fusion.mode={FUSION_CASES[id_]}")
        if bool(spec.get("fusion_weights")) != (id_ == "D3"):
            raise ValueError("Only D3 uses validation-optimized priors and requires the fitted weight artifact")
        if bool(spec.get("local_ai")) != (id_ == "D5"):
            raise ValueError("Only D5 uses local AI scoring and requires its endpoint and model")
    if spec.get("local_ai") and set(spec["local_ai"]) != {"endpoint", "model"}:
        raise ValueError("local_ai requires endpoint and model")
    evidence = {"images": [_fingerprint(path) for path in spec["images"]],
                "checkpoints": {key: _fingerprint(path) for key, path in spec["checkpoints"].items()},
                "config": _fingerprint(spec["config"])}
    evidence.update({key: spec[key] for key in ("device", "local_ai", "allow_synthetic_checkpoints") if key in spec})
    if spec.get("fusion_weights"):
        evidence["fusion_weights"] = _fingerprint(spec["fusion_weights"])
    start = perf_counter()
    prediction = reconstruct(spec["images"], spec["checkpoints"], config=spec["config"],
                             device=spec.get("device"), local_ai=spec.get("local_ai"),
                             fusion_weights=spec.get("fusion_weights"), asset_dir=out_dir / f"{id_}-assets",
                             allow_synthetic_checkpoints=spec.get("allow_synthetic_checkpoints", False))
    elapsed_ms = (perf_counter() - start) * 1000
    ir_path = out_dir / f"{id_}.prediction.json"
    ir_path.write_text(prediction.model_dump_json(indent=2) + "\n", encoding="utf-8")
    evidence["prediction"] = _fingerprint(ir_path)
    render_path = None
    if render:
        render_path = out_dir / f"{id_}.prediction.pdf"
        export_pdf(prediction, render_path)
        evidence["prediction_render"] = _fingerprint(render_path)
    return prediction, render_path, evidence, elapsed_ms


def _score_system(id_, spec, out_dir):
    if id_[0] not in {"D", "E"} or spec.keys() - SYSTEM_FIELDS or "reference" not in spec:
        raise ValueError("System evaluation requires a reference DocumentIR and a D or E case")
    if len(spec.keys() & {"prediction", "pipeline"}) != 1:
        raise ValueError("Specify one prediction DocumentIR or explicit reconstruction inputs")
    evidence = {key: _fingerprint(path) for key, path in spec.items() if key != "pipeline" and path is not None}
    if "pipeline" in spec:
        if "prediction_render" in spec:
            raise ValueError("Pipeline evaluation renders its own prediction")
        prediction, prediction_render, artifacts, elapsed_ms = _reconstruct_case(
            id_, spec["pipeline"], out_dir, bool(spec.get("reference_render"))
        )
        evidence.update(artifacts)
    else:
        prediction, prediction_render = read_document(spec["prediction"]), spec.get("prediction_render")
    result = evaluate(read_document(spec["reference"]), prediction,
                      spec.get("reference_render"), prediction_render,
                      _json(spec["weights"]) if spec.get("weights") else None)
    result["inference_confidence"] = prediction.confidence
    result["telemetry"] = prediction.telemetry
    if "pipeline" in spec:
        result["reconstruction_ms"] = elapsed_ms
    return result, evidence


def _check_result(id_, result):
    key = DISPLAY[id_[0]]
    if not isinstance(result, dict):
        raise ValueError("Metric file must contain a JSON object")
    if id_[0] in TASKS and result.get("task", TASKS[id_[0]]) != TASKS[id_[0]]:
        raise ValueError(f"{id_} received metrics for a different task")
    if result.get("variant") is not None and id_[0] in TASKS:
        expected = "baseline" if id_ in {"A1", "B1"} else "improved"
        if result["variant"] != expected:
            raise ValueError(f"{id_} expects the {expected} variant")
    value = result.get(key)
    if key == "score" and value is None:
        # IR can be measured without every annotation or render.
        if isinstance(result.get("raw"), dict) and result["raw"]:
            return "PARTIAL"
    if not _numeric(value) or value < 0 or (key != "cer" and value > 1):
        raise ValueError(f"Expected a finite {key} metric in the valid range")
    return "SYNTHETIC" if result.get("synthetic") is True else "MEASURED"


def _write_report(out_dir, rows):
    (out_dir / "ablation.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                           encoding="utf-8")
    table = [{**{key: row[key] for key in ("id", "case", "status", "source", "reason")},
              **_flatten(row.get("metrics", {}), "metrics.")} for row in rows]
    columns = list(dict.fromkeys(key for row in table for key in row))
    with (out_dir / "ablation.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(table)
    plots = []
    for group, metric in DISPLAY.items():
        group_rows = [row for row in rows if row["id"].startswith(group) and _numeric(row.get("metrics", {}).get(metric))]
        if not group_rows:
            continue
        upper = max(1, *(row["metrics"][metric] for row in group_rows))
        plots.append(f'<text x="12" y="{24 + len(plots) * 24}">Group {group} · {metric} (0–{upper:.3g})</text>')
        for row in group_rows:
            value = row["metrics"][metric]
            y = 21 + len(plots) * 24
            plots.append(
                f'<text x="20" y="{y}">{row["id"]}</text>'
                f'<rect x="90" y="{y - 12}" width="{(value / upper) * 280:.2f}" height="12" fill="#24685e"/>'
                f'<text x="385" y="{y}">{value:.4f} · {row["status"]}</text>'
            )
    if not plots:
        plots.append('<text x="12" y="24">No measured values</text>')
    height = 24 * (len(plots) + 1)
    (out_dir / "ablation.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="590" height="{height}" role="img">'
        f'<title>Observed ablation metrics</title><desc>Read the report for run provenance and comparability.</desc>'
        f'<rect width="590" height="{height}" fill="#fff"/><g fill="#20262c" font-family="sans-serif">'
        + "".join(plots) + "</g></svg>\n",
        encoding="utf-8",
    )


def run_study(plan, out_dir):
    """Each supplied case uses exactly one of metrics, model or system."""
    out_dir = Path(out_dir)
    if not isinstance(plan, dict):
        raise ValueError("Plan must be a JSON object keyed by case ID")
    unknown = plan.keys() - CASES.keys()
    if unknown:
        raise ValueError(f"Plan contains unknown case IDs: {sorted(unknown)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for id_, (name, protocol) in CASES.items():
        row = {"id": id_, "case": name, "protocol": protocol, "status": "NOT RUN", "source": None,
               "reason": "No explicit evaluation inputs"}
        rows.append(row)
        if id_ not in plan:
            continue
        job = plan[id_]
        try:
            if not isinstance(job, dict):
                raise ValueError("Case entry must be a JSON object")
            sources = job.keys() & {"metrics", "model", "system"}
            if len(sources) != 1 or job.keys() - sources - {"provenance"}:
                raise ValueError("Supply one of metrics, model, system and optional provenance")
            source = next(iter(sources))
            row["source"] = source
            if source == "metrics":
                evidence = {"metrics": _fingerprint(job["metrics"])}
                result = _json(job["metrics"])
            elif source == "model":
                result, evidence = _run_model(id_, job["model"], out_dir)
            else:
                result, evidence = _score_system(id_, job["system"], out_dir)
            # Validate imported JSON too, since the standard decoder accepts NaN and Infinity.
            json.dumps(result, allow_nan=False)
            status = _check_result(id_, result)
            reason = None
            if id_ == "A4" and not result.get("context_successes"):
                status, reason = "PARTIAL", "No successful context scoring call was observed"
            elif id_ == "D5" and not result.get("telemetry", {}).get("local_ai_successes"):
                status, reason = "PARTIAL", "No successful local AI scoring call was observed"
            elif status == "PARTIAL":
                reason = "Some system score components lack an annotation or render"
            row.update(status=status, reason=reason, metrics=result, evidence=evidence,
                       provenance=job.get("provenance"))
        except (OSError, RuntimeError, TypeError, ValueError, AttributeError, KeyError) as exc:
            row.update(status="FAILED", reason=str(exc))
    _write_report(out_dir, rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, help="JSON mapping case IDs to local inputs. Paths are relative to the working directory.")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = run_study(_json(args.plan) if args.plan else {}, args.out_dir)
    totals = {status: sum(row["status"] == status for row in rows) for status in sorted({row["status"] for row in rows})}
    print(json.dumps(totals))
    return int(any(row["status"] == "FAILED" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
