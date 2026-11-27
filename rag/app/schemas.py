"""Data backbone: every stored thing is a Unit (text | figure | table).

search_text is what we EMBED; artefact is what we RETURN; provenance ties them together.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

UnitType = Literal["text", "figure", "table"]


class Provenance(BaseModel):
    document_id: str | None = None
    page: int | None = None          # 1-based page number in the source document
    unit_id: str | None = None
    bbox: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1 in PDF points
    source_path: str | None = None

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.document_id:
            missing.append("document_id")
        if self.page is None or self.page < 1:
            missing.append("page")
        if not self.unit_id:
            missing.append("unit_id")
        return missing

    @property
    def is_sourced(self) -> bool:
        return not self.missing_fields()

    def citation(self) -> str:
        return f"{self.document_id} > p.{self.page} > {self.unit_id}"


class Artefact(BaseModel):
    """What we hand back. Exactly one of the fields is used, depending on unit type."""
    text: str | None = None                  # text: the span
    image_path: str | None = None            # figure: path relative to data_dir
    table_rows: list[list[str]] | None = None  # table: structured cells, first row = header
    table_image_path: str | None = None      # table: optional rendered image of the table


class Unit(BaseModel):
    type: UnitType
    search_text: str
    artefact: Artefact
    provenance: Provenance
    meta: dict = Field(default_factory=dict)  # caption source, heading, ocr score, ...

    @property
    def id(self) -> str:
        return self.provenance.unit_id or ""
