"""Render searchable Vietnamese PDF with embedded TrueType fonts."""
from html import escape
from hashlib import sha256
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as PDFImage, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle

from data.preprocessing import find_font
from exporters.docx_exporter import HEADINGS, visible_blocks


def _family(path):
    stem = Path(path).stem
    family = "VNDoc-" + sha256(str(Path(path).resolve()).encode()).hexdigest()[:10]
    for suffix in ("Bold", "Italic", "BoldItalic", ""):
        candidate = Path(path).with_name(stem.removesuffix("-Regular") + "-" + suffix + ".ttf")
        source = str(candidate) if suffix and candidate.is_file() else path
        pdfmetrics.registerFont(TTFont(family + suffix, source))
    pdfmetrics.registerFontFamily(family, normal=family, bold=family + "Bold", italic=family + "Italic",
                                 boldItalic=family + "BoldItalic")
    return family


def _text(value):
    return escape(value, quote=False).replace("\n", "<br/>")


def _table(cells, font, width):
    rows = max(cell.row + cell.row_span for cell in cells)
    cols = max(cell.column + cell.column_span for cell in cells)
    if rows * cols > 40000:
        raise ValueError("table grid is too large")
    values = [["" for _ in range(cols)] for _ in range(rows)]
    style = ParagraphStyle("TableText", fontName=font, fontSize=10, leading=13,
                           splitLongWords=True)
    commands = [("GRID", (0, 0), (-1, -1), .4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]
    for cell in cells:
        values[cell.row][cell.column] = Paragraph(_text(cell.text), style)
        if cell.column_span > 1 or cell.row_span > 1:
            commands.append(("SPAN", (cell.column, cell.row),
                             (cell.column + cell.column_span - 1, cell.row + cell.row_span - 1)))
    table = Table(values, colWidths=[width / cols] * cols)
    table.setStyle(TableStyle(commands))
    return table


def export_pdf(ir, destination, mode="fidelity", profile="source", font=None):
    if mode not in {"fidelity", "editable"} or profile not in {"source", "administrative", "legal", "academic", "scientific", "general"}:
        raise ValueError("invalid rendering mode or profile")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    family = _family(find_font(font))
    pdf = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=50, rightMargin=50,
                            topMargin=45, bottomMargin=45, title=ir.document_id)
    elements = []
    for index, page in enumerate(ir.pages):
        if index:
            elements.append(PageBreak())
        visible = list(visible_blocks(page))
        if not visible:
            elements.append(Paragraph(" ", ParagraphStyle("Empty", fontName=family)))
        for block in visible:
            if block.label == "table" and block.cells:
                elements.append(_table(block.cells, family, pdf.width - 10))
            elif block.image_path:
                item = PDFImage(block.image_path)
                item._restrictSize(min(pdf.width, pdf.width * (block.box.x2 - block.box.x1) / page.width),
                                   pdf.height * .75)
                elements.append(item)
            elif block.text:
                heading = block.label in HEADINGS
                inferred = block.style if mode == "fidelity" else None
                size = min(48, inferred.size_pt) if inferred and inferred.size_pt else (
                    16 if heading else 13 if profile == "administrative" else 11)
                alignment = {"left": TA_LEFT, "center": TA_CENTER, "right": TA_RIGHT, "justify": TA_JUSTIFY}
                style = ParagraphStyle("VNText", fontName=family, fontSize=size, leading=size * 1.25,
                                       spaceAfter=6, alignment=alignment.get(inferred.alignment if inferred else None, TA_LEFT))
                text = _text(block.text)
                if heading or inferred and inferred.bold:
                    text = f"<b>{text}</b>"
                if inferred and inferred.italic:
                    text = f"<i>{text}</i>"
                if inferred and inferred.underline:
                    text = f"<u>{text}</u>"
                elements.append(Paragraph(text, style))
        if visible and not any(block.text or block.cells or block.image_path for block in visible):
            elements.append(Paragraph(" ", ParagraphStyle("Empty", fontName=family)))
    pdf.build(elements)
    return destination
