import json
from xml.etree.ElementTree import parse

import pymupdf
import pytest

from schemas import Box, DocumentIR, LayoutBlock, PageIR, Style, TableCell


def fixture():
    return DocumentIR(document_id="test", mode="synthetic-demo", pages=[
        PageIR(source_id=0, position=0, width=100, height=100, blocks=[
            LayoutBlock(id="a", label="title", order=0, text="Quyết định",
                        box=Box(x1=1, y1=1, x2=40, y2=10), confidence=1, style=Style(bold=True)),
            LayoutBlock(id="b", label="table", order=1, box=Box(x1=1, y1=20, x2=40, y2=40),
                        confidence=1, cells=[TableCell(row=0, column=0, column_span=2, text="Đã ký")]),
        ]),
        PageIR(source_id=1, position=1, width=100, height=100),
    ])


def test_system_scores_all_dimensions_and_preserves_raw_metrics(tmp_path):
    from evaluation.eval_system import evaluate

    doc = fixture()
    render = tmp_path / "test.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((50, 50), "Text")
        pdf.new_page()
        pdf.save(render)

    result = evaluate(doc, doc, render, render)
    assert result["score"] == 1
    assert result["raw"]["text"]["cer"] == 0
    assert result["raw"]["layout"]["map50_95"] == 1
    assert result["raw"]["structure"]["cell_f1"] == 1
    assert result["sensitivity"]["text"]["double"] == 1
    assert result["synthetic"] is True
    prediction = fixture()
    prediction.pages[0].blocks[0].style.bold = False
    changed = evaluate(doc, prediction, render, render)
    assert changed["score"] == pytest.approx(5 / 6)
    assert changed["sensitivity"]["style"]["double"] == pytest.approx(5 / 7)
    assert changed["sensitivity"]["style"]["half"] == pytest.approx(5 / 5.5)


def test_missing_render_withholds_composite_and_structure_penalizes_dropped_cells():
    from evaluation.eval_system import evaluate

    reference = fixture()
    prediction = fixture()
    prediction.pages[0].blocks[1].cells = []
    prediction.pages[0].blocks[0].style = Style()
    prediction.pages.reverse()
    for position, page in enumerate(prediction.pages):
        page.position = position
    result = evaluate(reference, prediction)
    assert result["score"] is None
    assert result["components"]["style"] == 0
    assert result["raw"]["order"]["page_pairwise_accuracy"] == 0
    assert result["raw"]["structure"]["cell_f1"] == 0
    assert result["components"]["render"] is None


def test_ablation_reports_only_supplied_results(tmp_path):
    from evaluation.ablation_study import run_study

    metrics = tmp_path / "ocr.json"
    metrics.write_text(json.dumps({"task": "ocr", "split": "test", "variant": "baseline",
                                  "synthetic": True, "samples": 4, "cer": 0.5}))
    report = run_study({"A1": {"metrics": str(metrics)}}, tmp_path / "report")
    cases = {row["id"]: row for row in report}
    assert cases["A1"]["status"] == "SYNTHETIC"
    assert cases["A1"]["metrics"]["cer"] == 0.5
    assert cases["A2"]["status"] == "NOT RUN"
    assert cases["D5"]["status"] == "NOT RUN"
    assert len(cases) == 26
    assert (tmp_path / "report" / "ablation.csv").is_file()
    assert parse(tmp_path / "report" / "ablation.svg").getroot().tag == "{http://www.w3.org/2000/svg}svg"
    with pytest.raises(ValueError, match="unknown"):
        run_study({"Z9": {}}, tmp_path / "invalid")


def test_failed_import_does_not_claim_result_or_block_other_cases(tmp_path):
    from evaluation.ablation_study import run_study

    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"cer": NaN}', encoding="utf-8")
    reference = tmp_path / "reference.json"
    reference.write_text(fixture().model_dump_json(), encoding="utf-8")
    rows = run_study({"A1": {"metrics": str(invalid)},
                      "D4": {"system": {"reference": str(reference), "prediction": str(reference)}}},
                     tmp_path / "report")
    cases = {row["id"]: row for row in rows}
    assert cases["A1"]["status"] == "FAILED"
    assert "metrics" not in cases["A1"]
    assert cases["D4"]["status"] == "PARTIAL"
    assert cases["D4"]["metrics"]["components"]["text"] == 1
