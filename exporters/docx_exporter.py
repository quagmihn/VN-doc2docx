"""Render editable OOXML paragraphs, runs, lists, tables and original visual assets."""
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


HEADINGS = {"title", "subtitle", "chapter", "clause", "national_title"}


def _style(paragraph, block, mode):
    style = block.style
    if mode == "fidelity":
        if style.alignment:
            paragraph.alignment = getattr(WD_ALIGN_PARAGRAPH, style.alignment.upper())
        fmt = paragraph.paragraph_format
        if style.line_spacing:
            fmt.line_spacing = style.line_spacing
        if style.spacing_after_pt is not None:
            fmt.space_after = Pt(style.spacing_after_pt)
        if style.indent_pt is not None:
            fmt.left_indent = Pt(style.indent_pt)
    run = paragraph.add_run(block.text)
    if mode == "fidelity":
        run.bold, run.italic, run.underline = style.bold, style.italic, style.underline
        if style.font_family:
            run.font.name = style.font_family
        if style.size_pt:
            run.font.size = Pt(style.size_pt)
    return paragraph


def _table(document, cells):
    rows = max(cell.row + cell.row_span for cell in cells)
    cols = max(cell.column + cell.column_span for cell in cells)
    if rows * cols > 40000:
        raise ValueError("table grid is too large")
    table = document.add_table(rows=rows, cols=cols, style="Table Grid")
    for cell in cells:
        origin = table.cell(cell.row, cell.column)
        if cell.row_span > 1 or cell.column_span > 1:
            origin = origin.merge(table.cell(cell.row + cell.row_span - 1, cell.column + cell.column_span - 1))
        origin.text = cell.text


def visible_blocks(page):
    """Suppress only structural children already represented in the export."""
    by_id = {block.id: block for block in page.blocks}
    for block in sorted(page.blocks, key=lambda item: item.order):
        parent = by_id.get(block.parent_id)
        if parent and block.label == "text_line" and not block.image_path and block.text and block.text in parent.text.splitlines():
            continue
        if parent and block.label == "table_cell" and any(
            cell.box == block.box and cell.text == block.text for cell in parent.cells
        ):
            continue
        yield block


def export_docx(ir, destination, mode="fidelity", profile="source"):
    if mode not in {"fidelity", "editable"} or profile not in {"source", "administrative", "legal", "academic", "scientific", "general"}:
        raise ValueError("invalid rendering mode or profile")
    document = Document()
    normal = document.styles["Normal"]
    normal.font.name = "Times New Roman" if profile in {"administrative", "legal"} else "Noto Sans"
    normal.font.size = Pt(13 if profile == "administrative" else 11)
    for index, page in enumerate(ir.pages):
        section = document.sections[0] if index == 0 else document.add_section(WD_SECTION_START.NEW_PAGE)
        section.header.is_linked_to_previous = False
        section.footer.is_linked_to_previous = False
        section.top_margin = section.bottom_margin = Inches(.75)
        section.left_margin = section.right_margin = Inches(.8)
        if mode == "fidelity" and page.columns > 1:
            columns = section._sectPr.find(qn("w:cols"))
            if columns is None:
                columns = OxmlElement("w:cols")
                section._sectPr.append(columns)
            columns.set(qn("w:num"), str(page.columns))
        else:
            columns = section._sectPr.find(qn("w:cols"))
            if columns is not None:
                columns.set(qn("w:num"), "1")
        for block in visible_blocks(page):
            if block.label == "header" and block.text:
                _style(section.header.add_paragraph(), block, mode)
            elif block.label in {"footer", "page_number"} and block.text:
                _style(section.footer.add_paragraph(), block, mode)
            elif block.label == "table" and block.cells:
                _table(document, block.cells)
            elif block.image_path:
                width = Inches(min(6.0, max(.25, 6 * (block.box.x2 - block.box.x1) / page.width)))
                document.add_picture(block.image_path, width=width)
            elif block.text:
                style = ("Heading 1" if block.label in HEADINGS else
                         ("List Number" if block.text.lstrip()[:1].isdigit() else "List Bullet")
                         if block.label == "list_item" else "Normal")
                if style == "List Number":
                    # The recognized label is already present in the source text.
                    style = "Normal"
                _style(document.add_paragraph(style=style), block, mode)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document.save(destination)
    return destination
