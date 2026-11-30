#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python_bin="${VN_DOCX_PYTHON:-.venv/bin/python}"
device="${VN_DOCX_DEVICE:-cpu}"
out="${1:-outputs/smoke-$(date +%Y%m%d-%H%M%S)}"
if [[ -e "$out" ]]; then
  printf 'Output already exists: %s\n' "$out" >&2
  exit 1
fi
"$python_bin" -m pytest -q
"$python_bin" -m data.synthetic_generator --out "$out/data" --documents 6
for task in ocr layout order; do
  for variant in baseline improved; do
    work="$out/$task/$variant"
    "$python_bin" -m "training.train_$task" --config "configs/$task.yaml" \
      --manifest "$out/data/$task.jsonl" --out "$work" --variant "$variant" \
      --device "$device" --profile lite --epochs 1 --steps 2
    "$python_bin" -m "evaluation.eval_$task" --config "configs/$task.yaml" \
      --manifest "$out/data/$task.jsonl" --checkpoint "$work/best.pt" \
      --out "$work/evaluation.json" --device "$device" --profile lite --steps 2
  done
done
pages=("$out/data/doc-000/page-2.png" "$out/data/doc-000/page-1.png")
"$python_bin" main.py "${pages[@]}" --out "$out/demo.docx" --json "$out/demo.json" --demo-manifest "$out/data/demo.json"
"$python_bin" main.py "${pages[@]}" --out "$out/demo.pdf" --demo-manifest "$out/data/demo.json"
