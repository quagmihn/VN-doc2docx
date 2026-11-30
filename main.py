"""Reconstruct Vietnamese images to editable DOCX or searchable PDF."""
import argparse
from pathlib import Path

from pipeline import reconstruct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--json", type=Path, dest="json_out")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--fusion-weights", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--mode", choices=("fidelity", "editable"), default="fidelity")
    parser.add_argument("--profile", choices=("source", "administrative", "legal", "academic", "scientific", "general"), default="source")
    parser.add_argument("--demo-manifest", type=Path)
    parser.add_argument("--allow-synthetic-checkpoints", action="store_true")
    parser.add_argument("--local-ai", help="Optional loopback Ollama/llama.cpp scoring endpoint")
    parser.add_argument("--local-ai-model")
    for name in ("ocr", "layout", "order"):
        parser.add_argument(f"--{name}-checkpoint", type=Path)
    args = parser.parse_args()
    fmt = args.out.suffix.lower()
    if fmt not in {".docx", ".pdf"}:
        parser.error("--out must end in .docx or .pdf")
    artifacts = {task: value for task in ("ocr", "layout", "order") if (value := getattr(args, task + "_checkpoint"))}
    if args.local_ai and not args.local_ai_model:
        parser.error("--local-ai requires --local-ai-model")
    if args.json_out and args.out.resolve() == args.json_out.resolve():
        parser.error("document output and JSON must be distinct files")
    if args.out.exists() or args.json_out and args.json_out.exists():
        parser.error("output already exists; choose another path")
    result = reconstruct(args.images, artifacts or None, config=args.config, demo_manifest=args.demo_manifest,
                         device=args.device, allow_synthetic_checkpoints=args.allow_synthetic_checkpoints, fusion_weights=args.fusion_weights,
                         asset_dir=args.out.parent / (args.out.stem + "_assets"),
                         local_ai={"endpoint": args.local_ai, "model": args.local_ai_model} if args.local_ai else None)
    if fmt == ".docx":
        from exporters.docx_exporter import export_docx
        export_docx(result, args.out, args.mode, args.profile)
    else:
        from exporters.pdf_exporter import export_pdf
        export_pdf(result, args.out, args.mode, args.profile)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"{args.out} | {result.mode} | {len(result.pages)} pages")
    for warning in result.warnings:
        print(f"warning: {warning}")


if __name__ == "__main__":
    main()
