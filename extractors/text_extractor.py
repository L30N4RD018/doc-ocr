"""
Limpia bloques OCR y reconstruye texto plano.
"""

from __future__ import annotations
import re

_HYPHEN_BREAK = re.compile(r"(\w)-$")


def clean_blocks(typed_blocks: list[dict]) -> list[dict]:
    """
    Normaliza el texto de cada bloque (espacios múltiples) y fusiona palabras
    cortadas con guión al final de línea con el bloque siguiente.

    Returns:
        Nueva lista de bloques con texto limpio (no muta los originales).
    """
    cleaned: list[dict] = []

    for i, b in enumerate(typed_blocks):
        b = dict(b)
        b["text"] = re.sub(r"\s+", " ", b["text"].strip())
        cleaned.append(b)

    # Fusión de guiones de corte de línea
    result: list[dict] = []
    skip_next = False

    for i, b in enumerate(cleaned):
        if skip_next:
            skip_next = False
            continue

        if (
            i + 1 < len(cleaned)
            and b.get("block_type") == "paragraph"
            and cleaned[i + 1].get("block_type") == "paragraph"
            and _HYPHEN_BREAK.search(b["text"])
        ):
            merged = dict(b)
            merged["text"] = _HYPHEN_BREAK.sub(r"\1", b["text"]) + cleaned[i + 1]["text"]
            result.append(merged)
            skip_next = True
        else:
            result.append(b)

    return result


def blocks_to_text(typed_blocks: list[dict]) -> str:
    """
    Reconstruye texto plano desde bloques clasificados.
    Preserva marcadores de página.
    """
    lines: list[str] = []
    current_page: int | None = None

    for b in typed_blocks:
        page  = b.get("page", 1)
        btype = b.get("block_type", "paragraph")
        text  = b["text"].strip()

        if not text:
            continue

        # Marcador de página
        if page != current_page:
            if lines:
                lines.append("")
            lines.append(f"[PÁGINA {page}]")
            current_page = page

        # Filas de tabla ya extraídas por el detector geométrico:
        # solo omitir si el texto realmente aparece en alguna tabla
        if btype == "table_row":
            continue

        text = re.sub(r"\n+", " ", text)
        lines.append(text)

    return "\n".join(lines)
