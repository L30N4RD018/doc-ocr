"""
Modelos de datos genéricos para documentos estructurados.
Todos son dataclasses serializables con dataclasses.asdict().
"""

from __future__ import annotations
from dataclasses import dataclass, field


# ── Schemas genéricos ─────────────────────────────────────────────────────────

@dataclass
class RawBlock:
    """Bloque OCR clasificado con tipo semántico."""
    type: str = "paragraph"   # heading / paragraph / list_item / table_row / code
    text: str = ""
    level: int = 0
    page: int = 0
    bbox: list = field(default_factory=list)
    confidence: float = 0.0
    y: float = 0.0            # posición Y en la página (px) para ordenación con tablas


@dataclass
class CellData:
    """Celda individual con soporte para rowspan/colspan."""
    text: str = ""
    rowspan: int = 1
    colspan: int = 1
    is_placeholder: bool = False   # True → cubierta por span de otra celda


@dataclass
class TableStructure:
    """Tabla reconstruida desde bloques table_row."""
    headers: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    page: int = 0
    caption: str = ""
    y: float = 0.0   # posición Y en la página (px) para ordenación con bloques de texto
    cells_grid: list = field(default_factory=list)  # list[list[CellData]] — vacío si no hay spans


@dataclass
class Section:
    """Sección jerárquica del documento."""
    heading: str = ""
    level: int = 0
    blocks: list = field(default_factory=list)      # list[RawBlock]
    tables: list = field(default_factory=list)      # list[TableStructure]
    subsections: list = field(default_factory=list) # list[Section]


@dataclass
class DocumentStructure:
    """Representación estructural completa del documento."""
    title: str = ""
    sections: list = field(default_factory=list)    # list[Section]
    tables: list = field(default_factory=list)      # list[TableStructure] (sin asignar)
    raw_blocks: list = field(default_factory=list)  # list[RawBlock]