import json
from pathlib import Path

import pytest

from data.augmentation import transform_boxes
from data.dataset_loaders import DatasetError, load_records
from data.synthetic_generator import generate
from fusion.adaptive_fusion import adaptive_weights, reconcile
from pipeline import reconstruct
from schemas import Box, DocumentIR


def test_box_and_transform():
    import numpy as np

    with pytest.raises(ValueError):
        Box(x1=3, y1=1, x2=2, y2=5)
    assert transform_boxes([[0, 0, 6, 4]], np.array([[1, 0, 2], [0, 1, 3], [0, 0, 1]]), (10, 10)) == [[2, 3, 8, 7]]


def test_dataset_split_and_missing(tmp_path):
    with pytest.raises(DatasetError):
        load_records(tmp_path / "missing.jsonl", "ocr")
    generate(tmp_path, documents=3)
    records = load_records(tmp_path / "ocr.jsonl", "ocr")
    train_groups = {r["group_id"] for r in records if r["split"] == "train"}
    test_groups = {r["group_id"] for r in records if r["split"] == "test"}
    assert train_groups and test_groups and train_groups.isdisjoint(test_groups)


def test_fusion_uses_all_stages_and_orders():
    weights = adaptive_weights([0.8, 0.7, 0.4], [1, 1, 1])
    assert all(value > 0 for value in weights)
    assert sum(weights) == pytest.approx(1)
    ranked = reconcile([{"text": "Tiếng Việt", "confidence": .75}], "text")
    assert ranked[0]["text"] == "Tiếng Việt"


def test_demo_round_trip_and_exports(tmp_path):
    from docx import Document
    from pypdf import PdfReader

    generate(tmp_path / "fixture", documents=3)
    inputs = [tmp_path / "fixture" / f"doc-000/page-{i}.png" for i in [2, 1]]
    manifest = tmp_path / "fixture" / "demo.json"
    result = reconstruct(inputs, demo_manifest=manifest)
    assert [page.source_id for page in result.pages] == [1, 0]
    assert DocumentIR.model_validate_json(result.model_dump_json()) == result
    from exporters.docx_exporter import export_docx
    from exporters.pdf_exporter import export_pdf

    docx = export_docx(result, tmp_path / "test.docx")
    pdf = export_pdf(result, tmp_path / "test.pdf")
    document = Document(docx)
    assert any("Tiếng Việt" in p.text for p in document.paragraphs)
    assert "Nội dung" in document.tables[0].rows[0].cells[0].text
    assert document.tables[0].rows[0].cells[0]._tc is document.tables[0].rows[0].cells[1]._tc
    assert "Tiếng Việt" in PdfReader(pdf).pages[0].extract_text()
    with pytest.raises(ValueError, match="checkpoint"):
        reconstruct(inputs)


def test_fusion_fits_on_validation_and_restricts_remote_evaluator():
    from fusion.local_ai_evaluator import score_candidates
    from fusion.weight_optimizer import optimize

    samples = [{"group_id": "doc", "split": "val", "candidates": [
        {"confidence": {"ocr": .9, "layout": .4, "order": .4}, "quality": 1,
         "stage_quality": {"ocr": 1, "layout": .5, "order": .5}},
        {"confidence": {"ocr": .4, "layout": .9, "order": .9}, "quality": 0},
    ]}]
    selected = optimize(samples)
    assert selected["split"] == "val"
    assert selected["validation_quality"] == 1
    assert selected["calibration_candidates"] == 1
    with pytest.raises(ValueError, match="validation"):
        optimize([{**samples[0], "split": "test"}])
    with pytest.raises(ValueError, match="loopback"):
        score_candidates("http://example.org/api/generate", ["dữ liệu"], "model")


def test_layout_hierarchy_preserves_nonmatching_child_text():
    from PIL import Image
    from pipeline import _structure

    detections = [
        {"label": "figure", "box": [.1, .1, .9, .9], "confidence": .8},
        {"label": "text_line", "box": [.2, .2, .4, .3], "confidence": .8, "parent": 0},
        {"label": "table", "box": [.1, .5, .8, .8], "confidence": .8},
        {"label": "table_cell", "box": [.2, .55, .3, .65], "confidence": .8, "parent": 0},
    ]
    _, parents = _structure(detections, Image.new("RGB", (200, 300)), 0, None)
    assert parents == [None, None, None, 2]


def test_nested_text_stays_editable_in_exports(tmp_path):
    from docx import Document
    from pypdf import PdfReader

    from exporters.docx_exporter import export_docx
    from exporters.pdf_exporter import export_pdf
    from schemas import LayoutBlock, PageIR

    outer = LayoutBlock(id="parent", label="paragraph", box=Box(x1=0,y1=0,x2=10,y2=10), order=0, text="Đoạn đầu")
    child = LayoutBlock(id="child", label="paragraph", box=Box(x1=1,y1=1,x2=9,y2=9), order=1,
                        text="Đoạn lồng", parent_id="parent")
    ir = DocumentIR(document_id="fixture", mode="synthetic-demo", pages=[
        PageIR(source_id=0, position=0, width=10, height=10, blocks=[outer, child])
    ])
    file = export_docx(ir, tmp_path / "nested.docx")
    doc = Document(file)
    assert [p.text for p in doc.paragraphs] == ["Đoạn đầu", "Đoạn lồng"]
    doc.paragraphs[1].text = "Sửa được"
    doc.save(file)
    assert Document(file).paragraphs[1].text == "Sửa được"
    assert "Đoạn lồng" in PdfReader(export_pdf(ir, tmp_path / "nested.pdf")).pages[0].extract_text()


def test_order_chunking_keeps_every_page_via_model():
    from PIL import Image
    import torch
    from models import model3_order as api
    from pipeline import _order_pages

    pages = [{"image": Image.new("RGB", (24, 32), (240 + i, 255, 255)), "text": f"Trang {i + 1}"}
             for i in range(5)]
    model = api.OrderModel("improved").eval()
    with torch.inference_mode():
        result = _order_pages(api, model, pages, (32, 32), "cpu", {"max_pages_per_chunk": 2})
    assert result["flags"]["approximate_chunks"] == 3
    assert all(sorted(item["permutation"]) == list(range(5)) for item in result["candidates"])
