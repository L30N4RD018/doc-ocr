"""
Construye un DocumentStructure plano desde bloques clasificados y tablas extraídas.

Las tablas se insertan en la posición exacta donde aparecen en el documento
(por página + coordenada Y), nunca al final. El orden de lectura se respeta
mezclando bloques de texto y tablas en un único stream ordenado por (page, y).
"""

from __future__ import annotations
from dataclasses import asdict
from models.schemas import DocumentStructure, Section, RawBlock, TableStructure


def _table_texts(tables: list[TableStructure]) -> set[str]:
    """Recopila todos los textos de celda de las tablas extraídas (normalizados)."""
    texts: set[str] = set()
    for t in tables:
        td = t if not hasattr(t, "__dataclass_fields__") else asdict(t)
        for h in td.get("headers", []):
            s = str(h).strip().lower()
            if s:
                texts.add(s)
        for row in td.get("rows", []):
            vals = row.values() if isinstance(row, dict) else row
            for v in vals:
                s = str(v).strip().lower()
                if s:
                    texts.add(s)
    return texts


def _is_text_in_tables(text: str, table_text_set: set[str]) -> bool:
    """True si el texto del bloque aparece (parcial) en alguna celda de tabla."""
    norm = text.strip().lower()
    if not norm:
        return False
    # Coincidencia exacta
    if norm in table_text_set:
        return True
    # Coincidencia parcial: el texto del bloque es parte de una celda o viceversa
    for tt in table_text_set:
        if norm in tt or tt in norm:
            return True
    return False


def build_document(
    cleaned_blocks: list[dict],
    tables: list[TableStructure],
) -> DocumentStructure:
    """
    Construye la estructura del documento.

    Todo el contenido va a una sección única (contenido).
    Las tablas aparecen intercaladas con el texto en su posición (page, y).
    """
    raw_blocks = [_to_raw_block(b) for b in cleaned_blocks]

    title = ""
    _tbl_texts = _table_texts(tables)

    # ── Stream unificado: bloques + tablas ordenados por (page, y) ──────────
    content_stream: list[tuple[int, float, str, object]] = []

    for b in cleaned_blocks:
        content_stream.append((b.get("page", 1), b.get("y", 0.0), "block", b))

    for t in tables:
        td = t if not hasattr(t, "__dataclass_fields__") else asdict(t)
        content_stream.append((
            td.get("page", 1),
            float(td.get("y", 0.0)),
            "table",
            t,
        ))

    content_stream.sort(key=lambda x: (x[0], x[1]))

    # ── Sección única que recoge todo el contenido ───────────────────────────
    main_section = Section(
        heading="__contenido__", level=0,
        blocks=[], tables=[], subsections=[],
    )

    for _, _, kind, payload in content_stream:

        if kind == "block":
            btype = payload.get("block_type", "paragraph")

            if btype == "table_row" and _is_text_in_tables(payload.get("text", ""), _tbl_texts):
                pass  # texto ya capturado por el flujo "table"
            else:
                main_section.blocks.append(_to_raw_block(payload))

        elif kind == "table":
            main_section.tables.append(payload)

    sections = [main_section] if (main_section.blocks or main_section.tables) else []

    return DocumentStructure(
        title=title,
        sections=sections,
        tables=[],
        raw_blocks=raw_blocks,
    )


def _to_raw_block(b: dict) -> RawBlock:
    return RawBlock(
        type=b.get("block_type", "paragraph"),
        text=b["text"],
        level=b.get("level", 0),
        page=b.get("page", 0),
        bbox=b.get("bbox", []),
        confidence=b.get("confidence", 0.0),
        y=float(b.get("y", 0.0)),
    )
