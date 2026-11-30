# Graph Report - vn-docs2Docx  (2026-11-30)

## Corpus Check
- 63 files · ~31,004 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 3 file(s) not represented in the graph (top: (none) 2, .toml 1)

## Summary
- 547 nodes · 1210 edges · 30 communities (22 shown, 8 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 24 edges (avg confidence: 0.93)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- AGENTS.md
- pipeline.py
- model1_ocr.py
- json
- app.py
- eval_system.py
- model3_order.py
- engine.py
- torch
- balanced
- loss
- pipeline.yaml
- training
- training
- Tái dựng tài liệu tiếng Việt từ ảnh trang
- smoke.sh
- ablation_study.py
- VN-Doc2Docx
- VN-Doc2Docx — hướng dẫn làm việc
- Nhật ký quyết định
- Mô hình bố cục
- Kế hoạch triển khai
- Kiến trúc VN-Doc2Docx
- Tiến độ và bàn giao

## God Nodes (most connected - your core abstractions)
1. `reconstruct()` - 32 edges
2. `evaluate()` - 20 edges
3. `OCRModel` - 19 edges
4. `load_records()` - 17 edges
5. `DocumentIR` - 16 edges
6. `DatasetError` - 16 edges
7. `OrderModel` - 15 edges
8. `export_pdf()` - 14 edges
9. `run_study()` - 13 edges
10. `OrderTests` - 12 edges

## Surprising Connections (you probably didn't know these)
- `Hàm mục tiêu` --references--> `structure_consistency_loss()`  [INFERRED]
  docs/layout.md → models/model2_layout.py
- `Mô hình sắp thứ tự trang` --references--> `OrderModel`  [INFERRED]
  docs/order.md → models/model3_order.py
- `Mô hình sắp thứ tự trang` --references--> `semantic_order_consistency_loss()`  [INFERRED]
  docs/order.md → models/model3_order.py
- `2026-11-30 — Bản nghiên cứu PyTorch` --references--> `to_device()`  [EXTRACTED]
  TEST_REPORT.md → training/batches.py
- `OCR tiếng Việt theo dòng` --references--> `OCRModel`  [INFERRED]
  docs/ocr.md → models/model1_ocr.py

## Import Cycles
- None detected.

## Communities (30 total, 8 thin omitted)

### Community 1 - "pipeline.py"
Cohesion: 0.10
Nodes (30): Luồng thực thi, page_tensor(), _box(), _contains(), _continuity(), _coordinates(), _crop_targets(), _demo() (+22 more)

### Community 2 - "model1_ocr.py"
Cohesion: 0.07
Nodes (35): OCR tiếng Việt theo dòng, evaluate_snapshot(), _align(), _base(), character_confusions(), _counts(), diacritic_confusions(), _inputs() (+27 more)

### Community 3 - "json"
Cohesion: 0.21
Nodes (13): coco_records(), DatasetError, load_records(), _read(), assign_splits(), extract_pages(), main(), _materialize_image() (+5 more)

### Community 4 - "app.py"
Cohesion: 0.06
Nodes (25): annotated_page(), main(), present_result(), augment(), transform_boxes(), find_font(), line_tensor(), load_image() (+17 more)

### Community 5 - "eval_system.py"
Cohesion: 0.08
Nodes (27): _attributes(), _cell_keys(), _composite(), _detections(), evaluate(), main(), _match_blocks(), _mean_known() (+19 more)

### Community 6 - "model3_order.py"
Cohesion: 0.10
Nodes (13): Mô hình sắp thứ tự trang, metrics(), _decode(), _diagnostics(), _masked_bce(), OrderModel, predict(), semantic_order_consistency_loss() (+5 more)

### Community 7 - "engine.py"
Cohesion: 0.10
Nodes (16): score_candidates(), load(), test_fusion_fits_on_validation_and_restricts_remote_evaluator(), cli(), evaluate(), _layout_overlays(), load_model(), model_api() (+8 more)

### Community 8 - "torch"
Cohesion: 0.14
Nodes (13): _conv(), _decode_boxes(), _detection_losses(), LayoutModel, _match(), metrics(), _pairwise_box_scores(), predict() (+5 more)

### Community 9 - "balanced"
Cohesion: 0.08
Nodes (24): balanced, amp, batch_size, cpu_threads, grad_accum, line_width, page_size, workers (+16 more)

### Community 10 - "loss"
Cohesion: 0.09
Nodes (21): loss, bbox, class, font, giou, parent, proposal, structure (+13 more)

### Community 11 - "pipeline.yaml"
Cohesion: 0.10
Nodes (20): deskew, fusion, gating_strength, mode, priors, temperatures, layout, max_detections (+12 more)

### Community 12 - "training"
Cohesion: 0.11
Nodes (18): loss, base, diacritic, recognition, shape, tone, manifest, model (+10 more)

### Community 13 - "training"
Cohesion: 0.11
Nodes (17): loss, consistency, pairwise, rank, manifest, model, options, beam_width (+9 more)

### Community 14 - "Tái dựng tài liệu tiếng Việt từ ảnh trang"
Cohesion: 0.22
Nodes (9): Bài toán và phạm vi, Fusion và chỉ số, Giao thức thí nghiệm, Giới hạn và nguy cơ sai lệch, Model 1 · CNN–BiLSTM và CNN–Transformer, Model 2 · CNN detector và FPN–Transformer quan hệ, Model 3 · Thứ tự dựa trên ảnh, chữ và layout, Phương pháp đã công bố (+1 more)

### Community 22 - "ablation_study.py"
Cohesion: 0.16
Nodes (19): _check_model_recipe(), _check_result(), _fingerprint(), _flatten(), _json(), main(), _numeric(), _reconstruct_case() (+11 more)

### Community 23 - "VN-Doc2Docx"
Cohesion: 0.29
Nodes (7): Chuẩn bị dữ liệu, Chạy bản mẫu, Cài đặt, Fusion, pipeline và ứng dụng, Huấn luyện và đánh giá từng mô hình, Thí nghiệm nghiên cứu, VN-Doc2Docx

### Community 24 - "VN-Doc2Docx — hướng dẫn làm việc"
Cohesion: 0.40
Nodes (5): Bắt đầu và bàn giao phiên, Graphify, Nguyên tắc dự án, Phối hợp skill, VN-Doc2Docx — hướng dẫn làm việc

### Community 25 - "Nhật ký quyết định"
Cohesion: 0.40
Nodes (5): D-001 — Bàn giao cục bộ trong Git, D-002 — Graph cấu trúc cục bộ, D-003 — Phạm vi nghiên cứu và MVP cần xác nhận, D-004 — Ba mô hình PyTorch làm kiến trúc triển khai, Nhật ký quyết định

### Community 26 - "Mô hình bố cục"
Cohesion: 0.40
Nodes (4): Dữ liệu và dự đoán, Hàm mục tiêu, Mô hình bố cục, Đánh giá

### Community 27 - "Kế hoạch triển khai"
Cohesion: 0.40
Nodes (5): Kế hoạch triển khai, Mốc trước đó — Hợp đồng IR của MVP, Thiết lập môi trường Codex, Triển khai bản nghiên cứu PyTorch, Việc tiếp theo — dữ liệu thật và đối chứng

### Community 28 - "Kiến trúc VN-Doc2Docx"
Cohesion: 0.50
Nodes (4): Hợp đồng dữ liệu, Kiến trúc VN-Doc2Docx, Môi trường đã kiểm tra, Phạm vi nghiên cứu

### Community 29 - "Tiến độ và bàn giao"
Cohesion: 0.67
Nodes (3): 2026-11-30 — Bản triển khai PyTorch, 2026-11-30 — Thiết lập Codex, Tiến độ và bàn giao

## Knowledge Gaps
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Luồng thực thi` connect `pipeline.py` to `Kiến trúc VN-Doc2Docx`?**
  _High betweenness centrality (0.049) - this node is a cross-community bridge._
- **Should `pipeline.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09954751131221719 - nodes in this community are weakly interconnected._
- **Why does `Kiến trúc VN-Doc2Docx` connect `Kiến trúc VN-Doc2Docx` to `AGENTS.md`, `pipeline.py`?**
  _High betweenness centrality (0.048) - this node is a cross-community bridge._
- **Should `model1_ocr.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07213114754098361 - nodes in this community are weakly interconnected._
- **Why does `2026-11-30 — Bản nghiên cứu PyTorch` connect `ablation_study.py` to `pipeline.py`?**
  _High betweenness centrality (0.035) - this node is a cross-community bridge._
- **Should `app.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06448412698412699 - nodes in this community are weakly interconnected._
- **Should `eval_system.py` be split into smaller, more focused modules?**
  _Cohesion score 0.08333333333333333 - nodes in this community are weakly interconnected._