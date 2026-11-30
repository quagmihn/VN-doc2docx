"""Typed reconstruction contract. Box coordinates use processed image pixels."""
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Box(BaseModel):
    x1: float = Field(ge=0, allow_inf_nan=False)
    y1: float = Field(ge=0, allow_inf_nan=False)
    x2: float = Field(gt=0, allow_inf_nan=False)
    y2: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def valid_box(self):
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("box must have positive width and height")
        return self


class TextHypothesis(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)


class Style(BaseModel):
    bold: bool | None = None
    italic: bool | None = None
    underline: bool | None = None
    font_family: str | None = None
    size_pt: float | None = Field(default=None, gt=0, le=144)
    alignment: Literal["left", "center", "right", "justify"] | None = None
    line_spacing: float | None = Field(default=None, gt=0)
    spacing_after_pt: float | None = Field(default=None, ge=0)
    indent_pt: float | None = None
    source: Literal["observed", "estimated"] = "estimated"


class TableCell(BaseModel):
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    row_span: int = Field(default=1, ge=1)
    column_span: int = Field(default=1, ge=1)
    text: str = ""
    box: Box | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)


class LayoutBlock(BaseModel):
    id: str
    label: str
    box: Box
    order: int = Field(ge=0)
    parent_id: str | None = None
    text: str = ""
    hypotheses: list[TextHypothesis] = Field(default_factory=list)
    style: Style = Field(default_factory=Style)
    cells: list[TableCell] = Field(default_factory=list)
    image_path: str | None = None
    confidence: float = Field(default=0, ge=0, le=1)
    uncertain: bool = False

    @model_validator(mode="after")
    def disjoint_cells(self):
        occupied = set()
        for cell in self.cells:
            for row in range(cell.row, cell.row + cell.row_span):
                for col in range(cell.column, cell.column + cell.column_span):
                    if (row, col) in occupied:
                        raise ValueError("table cells overlap")
                    occupied.add((row, col))
        return self


class PageIR(BaseModel):
    source_id: int = Field(ge=0)
    position: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_to_processed: list[list[float]] | None = None
    columns: int = Field(default=1, ge=1)
    blocks: list[LayoutBlock] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_blocks(self):
        ids = {block.id for block in self.blocks}
        orders = {block.order for block in self.blocks}
        if len(ids) != len(self.blocks) or len(orders) != len(self.blocks):
            raise ValueError("block ids and reading positions must be unique per page")
        parents = {block.id: block.parent_id for block in self.blocks}
        for key in parents:
            visited = set()
            cursor = key
            while cursor is not None:
                if cursor in visited or cursor not in parents:
                    raise ValueError(f"invalid parent chain: {key}")
                visited.add(cursor)
                cursor = parents[cursor]
        for block in self.blocks:
            if block.box.x2 > self.width or block.box.y2 > self.height:
                raise ValueError(f"block outside page: {block.id}")
            if block.parent_id is not None and (block.parent_id not in ids or block.parent_id == block.id):
                raise ValueError(f"invalid block parent: {block.id}")
        return self


class DocumentIR(BaseModel):
    document_id: str
    pages: list[PageIR] = Field(min_length=1)
    mode: Literal["research", "synthetic-demo", "synthetic-checkpoints"]
    page_order_candidates: list[list[int]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)
    telemetry: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_positions(self):
        ids = {page.source_id for page in self.pages}
        if len(ids) != len(self.pages) or [page.position for page in self.pages] != list(range(len(self.pages))):
            raise ValueError("page ids must be unique and positions must be contiguous")
        if any(len(candidate) != len(ids) or set(candidate) != ids for candidate in self.page_order_candidates):
            raise ValueError("ordering candidate must include every input page once")
        return self
