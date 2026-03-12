"""
Analiza el layout de página: detección de columnas y marcado de filas de tabla.
"""

from __future__ import annotations


def detect_columns(blocks: list[dict], page_width: int | None = None) -> int:
    """
    Retorna 1 o 2 según si la página tiene layout de una o dos columnas.

    Estrategia: busca un gap horizontal sostenido en la zona central (35-65 % del ancho).
    """
    if not blocks:
        return 1

    pw = page_width or int(max(b["x"] + b["w"] for b in blocks)) + 1
    hist = [0] * pw
    for b in blocks:
        for xi in range(int(b["x"]), min(int(b["x"] + b["w"]), pw)):
            hist[xi] += 1

    center_start = int(pw * 0.35)
    center_end   = int(pw * 0.65)
    center_region = hist[center_start:center_end]

    if not center_region:
        return 1

    threshold = max(hist) * 0.08
    min_gap_px = 20

    gap_len = 0
    for cnt in center_region:
        if cnt <= threshold:
            gap_len += 1
        else:
            gap_len = 0
        if gap_len >= min_gap_px:
            return 2

    return 1


def reorder_for_columns(
    blocks: list[dict],
    n_cols: int,
    page_width: int | None = None,
) -> list[dict]:
    """
    Cuando hay 2 columnas reordena los bloques: columna izquierda de arriba a abajo,
    luego columna derecha de arriba a abajo.
    """
    if n_cols < 2 or not blocks:
        return blocks

    pw = page_width or int(max(b["x"] + b["w"] for b in blocks)) + 1
    mid = pw // 2

    left  = sorted([b for b in blocks if b["x"] + b["w"] / 2 < mid],  key=lambda b: b["y"])
    right = sorted([b for b in blocks if b["x"] + b["w"] / 2 >= mid], key=lambda b: b["y"])

    return left + right