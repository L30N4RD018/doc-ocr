"""
Clasifica cada bloque OCR con un block_type.

Única clasificación real: los bloques cuyo centroide cae dentro de una tabla
detectada geométricamente se marcan como table_row para no duplicar texto.
Todo lo demás es paragraph.
"""

from __future__ import annotations


def classify_blocks(
    blocks: list[dict],
    avg_h: float | None = None,
    table_bboxes: list[tuple[int, int, int, int]] | None = None,
) -> list[dict]:
    """
    Añade ``block_type`` y ``level`` a cada bloque in-place.

    - ``table_row``: centroide dentro de alguna bbox de tabla detectada.
    - ``paragraph``: todo lo demás.
    """
    if not blocks:
        return blocks

    _table_bboxes = table_bboxes or []

    for b in blocks:
        b["level"] = 0
        bx = b.get("x", 0)
        by = b.get("y", 0)
        bw = b.get("w", 0)
        bh = b.get("h", 0)
        cx = bx + bw / 2
        cy = by + bh / 2

        if any(tx <= cx <= tx + tw and ty <= cy <= ty + th
               for tx, ty, tw, th in _table_bboxes):
            b["block_type"] = "table_row"
        else:
            b["block_type"] = "paragraph"

    return blocks
