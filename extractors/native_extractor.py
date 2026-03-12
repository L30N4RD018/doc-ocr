"""
Extracción nativa de texto y tablas desde PDFs con texto vectorial embebido.

Usa pdfplumber para extraer texto en orden de lectura correcto y tablas con
sus bordes vectoriales — sin OCR, sin conversión a imagen, sin pérdida de
estructura. Solo se activa cuando el PDF tiene texto embebido real.

Requiere: pip install pdfplumber
"""

from __future__ import annotations
import logging
import re
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# Mínimo de caracteres extraíbles por página para considerar el PDF como vectorial.
# Páginas con menos de esto probablemente son imágenes escaneadas.
_MIN_CHARS_PER_PAGE = 50

# Fracción mínima de páginas que deben ser vectoriales para usar extracción nativa.
# Permite PDFs mixtos (mayoría vectorial con alguna página escaneada).
_MIN_VECTORIAL_RATIO = 0.5


def is_vectorial_pdf(pdf_path: str, sample_pages: int = 5) -> bool:
    """
    Detecta si un PDF tiene texto vectorial embebido o es un escaneado.

    Muestrea las primeras ``sample_pages`` páginas y cuenta cuántas tienen
    texto extraíble suficiente. Si la mayoría lo tienen, el PDF es vectorial.

    Args:
        pdf_path:     Ruta al archivo PDF.
        sample_pages: Número de páginas a muestrear para la detección.

    Returns:
        True si el PDF es vectorial (usar extracción nativa),
        False si es escaneado (usar pipeline OCR).
    """
    try:
        import pdfplumber
    except ImportError:
        log.warning("pdfplumber no instalado — asumiendo PDF escaneado. pip install pdfplumber")
        return False

    try:
        with pdfplumber.open(pdf_path) as pdf:
            n_pages = len(pdf.pages)
            pages_to_check = min(sample_pages, n_pages)
            vectorial_count = 0

            for i in range(pages_to_check):
                text = pdf.pages[i].extract_text() or ""
                if len(text.strip()) >= _MIN_CHARS_PER_PAGE:
                    vectorial_count += 1

            ratio = vectorial_count / pages_to_check if pages_to_check > 0 else 0
            is_vectorial = ratio >= _MIN_VECTORIAL_RATIO

            log.info(
                f"Detección PDF: {vectorial_count}/{pages_to_check} páginas vectoriales "
                f"(ratio={ratio:.2f}) → {'NATIVO' if is_vectorial else 'OCR'}"
            )
            return is_vectorial

    except Exception as e:
        log.warning(f"Error detectando tipo de PDF ({e}) — usando OCR como fallback")
        return False


def extract_native(
    pdf_path: str,
    pages: Optional[list[int]] = None,
) -> tuple[list[dict], list]:
    """
    Extrae texto y tablas de un PDF vectorial usando pdfplumber.

    Args:
        pdf_path: Ruta al archivo PDF.
        pages:    Páginas a procesar en base 1 (None = todas).

    Returns:
        Tupla (blocks, tables):
        - blocks: Lista de dicts con el mismo formato que OCREngine.extract_blocks()
                  para compatibilidad con el resto del pipeline.
        - tables: Lista de TableStructure con las tablas detectadas.
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("pip install pdfplumber")

    from models.schemas import TableStructure

    all_blocks: list[dict] = []
    all_tables: list[TableStructure] = []

    with pdfplumber.open(pdf_path) as pdf:
        n_pages = len(pdf.pages)
        page_indices = _resolve_pages(pages, n_pages)

        for page_num in page_indices:
            page = pdf.pages[page_num - 1]  # pdfplumber es base 0
            page_w = float(page.width)
            page_h = float(page.height)

            log.info(f"  Extracción nativa página {page_num:>3}/{n_pages}")

            # ── Tablas vectoriales ─────────────────────────────────
            # pdfplumber detecta tablas por sus líneas vectoriales,
            # exactamente lo que falla con OCR en este tipo de PDFs.
            page_tables = _extract_page_tables(page, page_num)
            all_tables.extend(page_tables)

            # Calcular bboxes de tablas para excluir ese texto del flujo general
            table_bboxes = [
                (t._bbox_x0, t._bbox_y0, t._bbox_x1, t._bbox_y1)
                for t in page_tables
                if hasattr(t, "_bbox_x0")
            ]

            # ── Texto fuera de tablas ──────────────────────────────
            page_blocks = _extract_page_blocks(page, page_num, table_bboxes, page_w, page_h)
            all_blocks.extend(page_blocks)

    log.info(f"Extracción nativa: {len(all_blocks)} bloques, {len(all_tables)} tablas")
    return all_blocks, all_tables


# ─────────────────────────────────────────────────────────────────────────────
# Helpers privados
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_pages(pages: Optional[list[int]], n_pages: int) -> list[int]:
    if pages:
        return [p for p in pages if 1 <= p <= n_pages]
    return list(range(1, n_pages + 1))


def _extract_page_tables(page, page_num: int) -> list:
    """
    Extrae tablas vectoriales de una página con pdfplumber.

    pdfplumber detecta las líneas del PDF y construye el grid de celdas.
    Esto es exactamente lo que el TableLineDetector hace con OpenCV sobre
    imágenes, pero sobre vectores — perfecto y sin ruido.
    """
    from models.schemas import TableStructure

    tables = []
    try:
        plumber_tables = page.find_tables()
    except Exception as e:
        log.debug(f"  p.{page_num}: find_tables() falló ({e})")
        return []

    for pt in plumber_tables:
        try:
            data = pt.extract()
        except Exception:
            continue

        if not data or len(data) < 2:
            continue

        # Filtrar filas completamente vacías
        data = [[cell or "" for cell in row] for row in data]
        data = [row for row in data if any(c.strip() for c in row)]

        if len(data) < 2:
            continue

        # Primera fila como headers si todas son cortas o en mayúsculas
        first_row = [str(c).strip() for c in data[0]]
        all_upper = all(c.isupper() or not c for c in first_row)
        all_short = all(len(c) < 40 for c in first_row)

        if len(data) > 1 and (all_upper or all_short):
            headers = first_row
            data_rows = data[1:]
        else:
            headers = [f"col_{i+1}" for i in range(len(first_row))]
            data_rows = data

        # Normalizar filas al número de headers
        n_cols = len(headers)
        rows = []
        for raw_row in data_rows:
            row = [str(c).strip() if c else "" for c in raw_row]
            # Ajustar longitud
            while len(row) < n_cols:
                row.append("")
            row = row[:n_cols]
            row_dict = dict(zip(headers, row))
            if any(v for v in row_dict.values()):
                rows.append(row_dict)

        if not rows:
            continue

        # Bbox de la tabla para excluir ese texto del flujo general
        bbox = pt.bbox  # (x0, top, x1, bottom) en coordenadas de página
        ts = TableStructure(
            headers=headers,
            rows=rows,
            page=page_num,
            caption="",
            y=float(bbox[1]),  # top de la tabla
        )
        # Guardar bbox como atributos extra para el filtrado de bloques
        ts._bbox_x0 = float(bbox[0])
        ts._bbox_y0 = float(bbox[1])
        ts._bbox_x1 = float(bbox[2])
        ts._bbox_y1 = float(bbox[3])

        tables.append(ts)

    return tables


def _extract_page_blocks(
    page,
    page_num: int,
    table_bboxes: list[tuple],
    page_w: float,
    page_h: float,
) -> list[dict]:
    """
    Extrae bloques de texto de una página excluyendo las regiones de tabla.

    pdfplumber.extract_words() devuelve cada palabra con su bbox.
    Las agrupamos en líneas por proximidad en Y, igual que hace el OCR engine,
    para producir bloques compatibles con el resto del pipeline.
    """
    try:
        words = page.extract_words(
            x_tolerance=3,
            y_tolerance=3,
            keep_blank_chars=False,
            use_text_flow=True,
        )
    except Exception as e:
        log.debug(f"  p.{page_num}: extract_words() falló ({e})")
        return []

    if not words:
        return []

    # Filtrar palabras dentro de bboxes de tabla
    filtered_words = []
    for w in words:
        cx = (w["x0"] + w["x1"]) / 2
        cy = (w["top"] + w["bottom"]) / 2
        in_table = any(
            bx0 <= cx <= bx1 and by0 <= cy <= by1
            for (bx0, by0, bx1, by1) in table_bboxes
        )
        if not in_table:
            filtered_words.append(w)

    if not filtered_words:
        return []

    # Agrupar palabras en líneas por proximidad en Y
    avg_h = sum(w["bottom"] - w["top"] for w in filtered_words) / len(filtered_words)
    tol = max(avg_h * 0.6, 4)

    sorted_words = sorted(filtered_words, key=lambda w: (w["top"], w["x0"]))
    lines: list[list[dict]] = []
    current_line = [sorted_words[0]]
    ref_y = sorted_words[0]["top"]

    for w in sorted_words[1:]:
        if abs(w["top"] - ref_y) <= tol:
            current_line.append(w)
        else:
            lines.append(sorted(current_line, key=lambda w: w["x0"]))
            current_line = [w]
            ref_y = w["top"]
    lines.append(sorted(current_line, key=lambda w: w["x0"]))

    # Convertir líneas a bloques compatibles con el pipeline
    blocks = []
    for line in lines:
        if not line:
            continue
        text = " ".join(w["text"] for w in line).strip()
        if not text:
            continue

        x0 = min(w["x0"] for w in line)
        y0 = min(w["top"] for w in line)
        x1 = max(w["x1"] for w in line)
        y1 = max(w["bottom"] for w in line)

        blocks.append({
            "text":       text,
            "x":          float(x0),
            "y":          float(y0),
            "w":          float(x1 - x0),
            "h":          float(y1 - y0),
            "page":       page_num,
            "confidence": 1.0,   # texto nativo = confianza perfecta
            "bbox":       [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        })

    return blocks