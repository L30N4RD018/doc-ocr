"""
Extrae estructuras de tabla desde bloques clasificados como 'table_row'.
"""

from __future__ import annotations
from models.schemas import TableStructure

# Número máximo de bloques no-table_row consecutivos que se toleran dentro de una tabla
# antes de considerarla cerrada. Valor 1: tolera exactamente un párrafo de continuación
# de celda entre filas (celdas con descripción larga). Con valores mayores se absorben
# párrafos de texto que siguen a la tabla y se confunden como datos de la última fila.
_MAX_GAP = 1


def extract_tables(typed_blocks: list[dict]) -> list[TableStructure]:
    """
    Agrupa bloques de tipo ``table_row`` e infiere encabezados y filas.

    Tolerancia de gap: hasta ``_MAX_GAP`` bloques no-table_row consecutivos dentro
    de una secuencia de filas de tabla se absorben como continuación de celda,
    evitando que celdas de descripción larga fragmenten la tabla.

    Returns:
        Lista de ``TableStructure``; una por tabla detectada.
    """
    tables: list[TableStructure] = []
    i = 0
    n = len(typed_blocks)

    while i < n:
        if typed_blocks[i].get("block_type") != "table_row":
            i += 1
            continue

        # Recopilar bloque de filas con tolerancia de gap
        page = typed_blocks[i].get("page", 0)
        j = i
        row_blocks: list[dict] = []
        gap_count = 0

        while j < n and typed_blocks[j].get("page", 0) == page:
            b = typed_blocks[j]
            if b.get("block_type") == "table_row":
                row_blocks.append(b)
                gap_count = 0
            else:
                gap_count += 1
                if gap_count > _MAX_GAP:
                    break
                # Absorber el bloque como continuación de celda
                absorbed = dict(b)
                absorbed["block_type"] = "table_row"
                absorbed["_absorbed"] = True
                row_blocks.append(absorbed)
            j += 1

        # Eliminar trailing gaps absorbidos al final
        while row_blocks and row_blocks[-1].get("_absorbed"):
            row_blocks.pop()

        if len(row_blocks) >= 2:
            tables.append(_build_table(row_blocks, page))

        i = j

    return tables


# ──────────────────────────────────────────────────────────────────────────────

def _build_table(row_blocks: list[dict], page: int) -> TableStructure:
    row_groups = _group_by_y(row_blocks)

    if not row_groups:
        return TableStructure(headers=[], rows=[], page=page, caption="", y=0.0)

    # Y de la tabla = Y del primer bloque
    table_y = float(row_blocks[0].get("y", 0.0)) if row_blocks else 0.0

    first_texts = [b["text"] for b in row_groups[0]]

    # Usar la primera fila como encabezado si:
    # - todos los textos están en mayúsculas, O
    # - todos son cortos (< 35 chars) Y la tabla tiene más de 1 fila de datos
    # No usar como header si algún texto es largo (probablemente datos)
    all_upper   = all(t.isupper() for t in first_texts)
    all_short   = all(len(t) < 35 for t in first_texts)
    has_data_rows = len(row_groups) > 1

    use_first_as_header = has_data_rows and (all_upper or all_short)

    if use_first_as_header:
        headers   = first_texts
        data_rows = row_groups[1:]
    else:
        headers   = [f"col_{i + 1}" for i in range(len(first_texts))]
        data_rows = row_groups

    rows = []
    for row in data_rows:
        if len(row) == 1 and row[0].get("_absorbed"):
            # Bloque absorbido (continuación de celda multilínea):
            # concatenar al último valor de la columna de descripción.
            last_header = headers[-1] if headers else "col_1"
            if rows:
                prev = rows[-1]
                existing = prev.get(last_header, "").strip()
                prev[last_header] = (existing + " " + row[0]["text"]).strip()
            else:
                rows.append({h: "" for h in headers[:-1]} | {last_header: row[0]["text"]})
        elif len(row) == 1:
            # Celda única no absorbida: asignarla a la última columna
            last_header = headers[-1] if headers else "col_1"
            rows.append({h: "" for h in headers[:-1]} | {last_header: row[0]["text"]})
        else:
            rows.append({
                (headers[ci] if ci < len(headers) else f"col_{ci + 1}"): b["text"]
                for ci, b in enumerate(row)
            })

    return TableStructure(
        headers=headers,
        rows=[r for r in rows if any(r.values())],
        page=page,
        caption="",
        y=table_y,
    )


def _group_by_y(blocks: list[dict], tol: float | None = None) -> list[list[dict]]:
    """
    Agrupa bloques por similitud en Y (misma fila visual).

    La tolerancia se calcula dinámicamente como 60 % de la altura media de los bloques,
    con un mínimo de 12 px. Más robusto que la tolerancia fija anterior (12 px fijo)
    para páginas con distintas densidades de texto o tablas con celdas altas.
    """
    if not blocks:
        return []

    if tol is None:
        avg_h = sum(b.get("h", 0) for b in blocks) / len(blocks)
        tol = max(avg_h * 0.6, 12.0)

    sorted_b = sorted(blocks, key=lambda b: b["y"])
    groups: list[list[dict]] = []
    current = [sorted_b[0]]
    ref_y   = sorted_b[0]["y"]

    for b in sorted_b[1:]:
        if abs(b["y"] - ref_y) <= tol:
            current.append(b)
        else:
            groups.append(sorted(current, key=lambda b: b["x"]))
            current = [b]
            ref_y   = b["y"]

    groups.append(sorted(current, key=lambda b: b["x"]))
    return groups