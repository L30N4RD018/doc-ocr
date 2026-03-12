"""
Detección geométrica de tablas mediante contornos sobre grilla H+V.

Estrategia (validada empíricamente en escaneos industriales):
  1. Binarización con umbral fijo (Gaussian blur + threshold inverso).
  2. Extracción de líneas H (kernel horizontal largo) y V (kernel vertical alto).
  3. Dilatación para cerrar gaps de escaneo → grilla combinada.
  4. findContours(RETR_TREE) sobre la grilla → cada contorno cerrado es una celda.
  5. Filtrado por área, dimensiones y proporción respecto a la imagen
     para eliminar contornos padre (la tabla entera) y ruido.
  6. Deduplicación por IoU para eliminar contornos solapados.
  7. Agrupación por proximidad dinámica → una DetectedTable por tabla.
  8. Asignación fila/col por clustering en Y y X.
  9. OCR celda por celda → TableStructure.

Flujo OCR optimizado (batch):
  - _preprocess_cell(): CPU puro — crop + blanqueo de borde + CLAHE + padding +
    upscale. Sin tocar el modelo. Devuelve el Path del PNG listo.
  - extract_text(): preprocesa TODAS las celdas primero (CPU), luego llama a
    ocr_engine.extract_blocks_batch() UNA SOLA VEZ con la lista completa de
    paths. Elimina el overhead de N roundtrips al modelo por tabla.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image
    from ocr import OCREngine

from models.schemas import TableStructure, CellData

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  Dataclasses
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CellBBox:
    row: int
    col: int
    x: int
    y: int
    w: int
    h: int
    rowspan: int = 1   # calculado geométricamente en _assign_row_col
    colspan: int = 1   # calculado geométricamente en _assign_row_col


@dataclass
class DetectedTable:
    page: int
    x: int
    y: int
    w: int
    h: int
    cells: list
    n_rows: int
    n_cols: int


# ─────────────────────────────────────────────────────────────────────────────
#  Detector
# ─────────────────────────────────────────────────────────────────────────────

class TableLineDetector:
    """
    Detecta tablas con bordes completos visibles en imágenes de página.

    Args:
        h_kernel_len:     Píxeles mínimos de longitud para línea horizontal. Default 60.
        v_kernel_len:     Píxeles mínimos de longitud para línea vertical. Default 60.
        dilate_thickness: Grosor de dilatación para cerrar gaps de escaneo. Default 3.
        binary_threshold: Umbral de binarización (0-255). Default 180.
        min_cell_area:    Área mínima en px² para considerar una celda. Default 1500.
        min_cell_w:       Ancho mínimo de celda en px. Default 30.
        min_cell_h:       Alto mínimo de celda en px. Default 15.
        max_cell_ratio:   Fracción máxima de imagen que puede ocupar un contorno. Default 0.85.
        parent_h_ratio:   Un contorno con h > img_h*parent_h_ratio Y w > img_w*parent_w_ratio
                          se considera bbox de tabla completa y se descarta. Default 0.15.
        parent_w_ratio:   Ver parent_h_ratio. Default 0.40.
        min_table_cells:  Celdas mínimas para considerar algo una tabla. Default 4.
        proximity_ratio:  Multiplicador del alto medio de celda para proximidad entre celdas. Default 1.5.
        iou_threshold:    IoU máximo para considerar dos contornos duplicados. Default 0.7.
        row_tolerance:    Tolerancia en px para agrupar celdas en la misma fila. Default 15.
        min_ocr_side:     Upscale si algún lado del crop es menor a esto. Default 800.
    """

    def __init__(
        self,
        h_kernel_len: int = 60,
        v_kernel_len: int = 60,
        dilate_thickness: int = 3,
        binary_threshold: int = 180,
        min_cell_area: int = 1500,
        min_cell_w: int = 30,
        min_cell_h: int = 15,
        max_cell_ratio: float = 0.85,
        parent_h_ratio: float = 0.15,
        parent_w_ratio: float = 0.40,
        min_table_cells: int = 4,
        proximity_ratio: float = 1.5,
        iou_threshold: float = 0.7,
        row_tolerance: int = 15,
        min_ocr_side: int = 800,
    ):
        self.h_kernel_len     = h_kernel_len
        self.v_kernel_len     = v_kernel_len
        self.dilate_thickness = dilate_thickness
        self.binary_threshold = binary_threshold
        self.min_cell_area    = min_cell_area
        self.min_cell_w       = min_cell_w
        self.min_cell_h       = min_cell_h
        self.max_cell_ratio   = max_cell_ratio
        self.parent_h_ratio   = parent_h_ratio
        self.parent_w_ratio   = parent_w_ratio
        self.min_table_cells  = min_table_cells
        self.proximity_ratio  = proximity_ratio
        self.iou_threshold    = iou_threshold
        self.row_tolerance     = row_tolerance
        self.min_ocr_side      = min_ocr_side
        self._cv2              = self._import_cv2()

    @staticmethod
    def _import_cv2():
        try:
            import cv2
            return cv2
        except ImportError:
            log.error("opencv-python-headless no encontrado.")
            return None

    # ─────────────────────────────────────────────────────────────
    # API pública
    # ─────────────────────────────────────────────────────────────

    def detect(self, image: "Image.Image", page: int = 1) -> list[DetectedTable]:
        """Detecta tablas bordeadas en una imagen de página PIL."""
        if self._cv2 is None:
            return []

        cv2 = self._cv2
        img_bgr = self._pil_to_bgr(image, cv2)
        h_img, w_img = img_bgr.shape[:2]
        image_area = h_img * w_img

        binary        = self._binarize(img_bgr, cv2)
        h_mask, v_mask = self._extract_lines(binary, cv2)
        grid           = self._build_grid(h_mask, v_mask, cv2)
        raw_cells      = self._find_cells(grid, image_area, h_img, w_img, cv2)

        log.debug(f"p.{page}: {len(raw_cells)} celdas crudas")
        if not raw_cells:
            return []

        tables = self._group_into_tables(raw_cells, page)

        for t in tables:
            log.info(f"  p.{page} Tabla: {t.n_rows}f × {t.n_cols}c  pos=({t.x},{t.y})")
        return tables

    def extract_text(
        self,
        image: "Image.Image",
        table: DetectedTable,
        ocr_engine: "OCREngine",
        tmp_dir: str | Path,
        min_conf: float = 0.50,
    ) -> TableStructure:
        """
        OCR de todas las celdas de la tabla en batch.

        Flujo en tres fases:
          1. Preprocesamiento CPU: recortar y preparar cada celda como PNG
             (blanqueo de bordes, CLAHE, padding, upscale). Sin GPU.
          2. Inferencia batch: una única llamada a extract_blocks_batch()
             con todos los paths de celda → un solo roundtrip al modelo.
          3. Mapeo: asignar cada resultado de vuelta a su (row, col) y
             construir cells_grid / headers / rows como antes.
        """
        tmp = Path(tmp_dir)
        tmp.mkdir(parents=True, exist_ok=True)
        img_w, img_h = image.size

        # ── Fase 1: preprocesamiento CPU de todas las celdas ──────────────────
        # Generamos todos los crops antes de tocar el modelo.
        # Las celdas demasiado pequeñas quedan fuera (path=None).
        cell_paths: list[tuple[CellBBox, Path]] = []
        for cell in table.cells:
            path = self._preprocess_cell(image, cell, tmp, img_w, img_h)
            if path is not None:
                cell_paths.append((cell, path))

        log.debug(
            f"  Tabla p.{table.page} ({table.n_rows}×{table.n_cols}): "
            f"{len(cell_paths)}/{len(table.cells)} celdas para OCR"
        )

        # ── Fase 2: inferencia batch — UNA sola llamada a predict() ──────────
        paths_only   = [str(p) for _, p in cell_paths]
        batch_results = ocr_engine.extract_blocks_batch(paths_only, min_conf=min_conf)

        # ── Fase 3: mapear resultados → (row, col) y limpiar archivos ────────
        cell_texts: dict[tuple[int, int], str] = {}
        for (cell, path), blocks in zip(cell_paths, batch_results):
            path.unlink(missing_ok=True)   # liberar disco inmediatamente
            if blocks:
                cell_texts[(cell.row, cell.col)] = " ".join(
                    b["text"].strip()
                    for b in sorted(blocks, key=lambda b: (b["y"], b["x"]))
                    if b["text"].strip()
                )
            else:
                cell_texts[(cell.row, cell.col)] = ""

        # Celdas sin path (demasiado pequeñas) → texto vacío
        for cell in table.cells:
            cell_texts.setdefault((cell.row, cell.col), "")

        # ── Construir cells_grid con spans ────────────────────────────────────
        cells_grid, has_spans = self._build_cells_grid(
            cell_texts, table,
            avg_row_h=table.h / max(table.n_rows, 1),
            avg_col_w=table.w / max(table.n_cols, 1),
        )

        # headers / rows para compatibilidad con tablas simples (sin spans)
        headers = []
        for c in range(table.n_cols):
            cd = cells_grid[0][c] if cells_grid else None
            text = cd.text.strip() if cd and not cd.is_placeholder else ""
            headers.append(text or f"col_{c + 1}")

        rows = []
        for r in range(1, table.n_rows):
            row_dict = {}
            for c in range(table.n_cols):
                cd = cells_grid[r][c] if r < len(cells_grid) and c < len(cells_grid[r]) else None
                text = cd.text.strip() if cd and not cd.is_placeholder else ""
                row_dict[headers[c]] = text
            if any(v for v in row_dict.values()):
                rows.append(row_dict)

        return TableStructure(
            headers=headers, rows=rows,
            page=table.page, caption="", y=float(table.y),
            cells_grid=cells_grid if has_spans else [],
        )

    def save_debug_image(
        self,
        image: "Image.Image",
        tables: list[DetectedTable],
        path: str | Path,
    ) -> None:
        if self._cv2 is None:
            return
        cv2 = self._cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img   = np.array(image.convert("RGB"))
        debug = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        for t in tables:
            cv2.rectangle(debug, (t.x, t.y), (t.x + t.w, t.y + t.h), (0, 200, 0), 3)
            for cell in t.cells:
                cv2.rectangle(
                    debug,
                    (cell.x, cell.y),
                    (cell.x + cell.w, cell.y + cell.h),
                    (255, 80, 0), 1,
                )
            label = f"T {t.n_rows}x{t.n_cols}"
            font  = cv2.FONT_HERSHEY_SIMPLEX
            scale = max(min(t.w / 400, 0.8), 0.4)
            thick = max(int(scale * 2), 1)
            (tw, th), base = cv2.getTextSize(label, font, scale, thick)
            lx, ly = t.x + 6, t.y + th + 6
            cv2.rectangle(debug, (lx-2, ly-th-2), (lx+tw+2, ly+base), (0,0,0), -1)
            cv2.putText(debug, label, (lx, ly), font, scale, (255,255,255), thick, cv2.LINE_AA)

        cv2.imwrite(str(path), debug)
        log.info(f"Debug guardada → {path}")

    # ─────────────────────────────────────────────────────────────
    # Detección — privado
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _pil_to_bgr(image: "Image.Image", cv2) -> np.ndarray:
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    def _binarize(self, img_bgr: np.ndarray, cv2) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(
            blurred, self.binary_threshold, 255, cv2.THRESH_BINARY_INV
        )
        return binary

    def _extract_lines(self, binary: np.ndarray, cv2):
        h_ker  = cv2.getStructuringElement(cv2.MORPH_RECT, (self.h_kernel_len, 1))
        h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_ker)
        v_ker  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, self.v_kernel_len))
        v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_ker)
        return h_mask, v_mask

    def _build_grid(self, h_mask: np.ndarray, v_mask: np.ndarray, cv2) -> np.ndarray:
        grid = cv2.add(h_mask, v_mask)
        d   = self.dilate_thickness
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
        return cv2.dilate(grid, ker)

    def _find_cells(
        self,
        grid: np.ndarray,
        image_area: int,
        img_h: int,
        img_w: int,
        cv2,
    ) -> list[tuple]:
        ker     = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(grid, ker, iterations=1)
        contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        cells = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if area < self.min_cell_area:
                continue
            if w < self.min_cell_w or h < self.min_cell_h:
                continue
            if area > image_area * self.max_cell_ratio:
                continue
            if h > img_h * self.parent_h_ratio and w > img_w * self.parent_w_ratio:
                continue
            cells.append((x, y, w, h))

        return self._dedup(cells)

    def _dedup(self, cells: list[tuple]) -> list[tuple]:
        if not cells:
            return []
        cells = sorted(cells, key=lambda c: c[2] * c[3], reverse=True)
        keep  = []
        for cell in cells:
            if not any(self._iou(cell, k) > self.iou_threshold for k in keep):
                keep.append(cell)
        return keep

    @staticmethod
    def _iou(a, b) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(ax, bx); iy = max(ay, by)
        iw = max(0, min(ax+aw, bx+bw) - ix)
        ih = max(0, min(ay+ah, by+bh) - iy)
        inter = iw * ih
        union = aw*ah + bw*bh - inter
        return inter / union if union > 0 else 0

    def _group_into_tables(
        self,
        cells: list[tuple],
        page: int,
    ) -> list[DetectedTable]:
        avg_h     = sum(c[3] for c in cells) / len(cells)
        proximity = max(15, int(avg_h * self.proximity_ratio))
        used      = [False] * len(cells)
        groups    = []

        for i, cell in enumerate(cells):
            if used[i]:
                continue
            group = [i]
            used[i] = True
            gx, gy, gw, gh = cell

            changed = True
            while changed:
                changed = False
                for j, other in enumerate(cells):
                    if used[j]:
                        continue
                    ox, oy, ow, oh = other
                    if (ox < gx+gw+proximity and ox+ow > gx-proximity and
                            oy < gy+gh+proximity and oy+oh > gy-proximity):
                        group.append(j)
                        used[j] = True
                        changed  = True
                        nx = min(gx, ox); ny = min(gy, oy)
                        gw = max(gx+gw, ox+ow) - nx
                        gh = max(gy+gh, oy+oh) - ny
                        gx, gy = nx, ny

            if len(group) >= self.min_table_cells:
                groups.append((gx, gy, gw, gh, [cells[k] for k in group]))

        tables = []
        for gx, gy, gw, gh, group_cells in groups:
            if len(group_cells) < self.min_table_cells:
                continue
            structured, n_rows, n_cols = self._assign_row_col(group_cells)
            tables.append(DetectedTable(
                page=page, x=gx, y=gy, w=gw, h=gh,
                cells=structured, n_rows=n_rows, n_cols=n_cols,
            ))

        tables.sort(key=lambda t: (t.y, t.x))
        return tables

    def _assign_row_col(self, cells: list[tuple]) -> tuple[list[CellBBox], int, int]:
        """
        Asigna fila/columna lógica a cada celda física y calcula rowspan/colspan
        directamente desde las coordenadas, sin depender de promedios globales.

        Estrategia:
          - Recoge todos los bordes Y (top/bottom) y X (left/right) de todas
            las celdas, los agrupa por proximidad → lista de cortes reales.
          - Cada celda ocupa [r0, r1) filas y [c0, c1) columnas según dónde
            caigan sus bordes en esas listas de cortes.
          - rowspan = r1 - r0;  colspan = c1 - c0.
            Se guardan directamente en CellBBox para que _build_cells_grid
            no tenga que re-estimarlos con promedios.
        """
        tol = self.row_tolerance

        # ── Recopilar todos los bordes ───────────────────────────────────────
        y_edges: list[float] = []
        x_edges: list[float] = []
        for x, y, w, h in cells:
            y_edges += [float(y), float(y + h)]
            x_edges += [float(x), float(x + w)]

        def _cluster_edges(edges: list[float]) -> list[float]:
            """Agrupa bordes cercanos (tol px) y devuelve el centroide de cada grupo.
            Compara contra la media del cluster para ser robusto ante bordes desalineados."""
            sorted_e = sorted(set(edges))
            clusters: list[list[float]] = []
            for e in sorted_e:
                if clusters and abs(e - sum(clusters[-1]) / len(clusters[-1])) <= tol:
                    clusters[-1].append(e)
                else:
                    clusters.append([e])
            return [sum(c) / len(c) for c in clusters]

        row_cuts = _cluster_edges(y_edges)   # posiciones Y de cada línea horizontal
        col_cuts = _cluster_edges(x_edges)   # posiciones X de cada línea vertical

        def _find_cut(val: float, cuts: list[float]) -> int:
            """Índice del corte más cercano a val."""
            return min(range(len(cuts)), key=lambda i: abs(cuts[i] - val))

        # Primera pasada: calcular posición lógica de cada celda
        raw: list[tuple[int,int,int,int,int,int,int,int]] = []  # x,y,w,h,r0,r1,c0,c1
        for x, y, w, h in cells:
            r0 = _find_cut(float(y),     row_cuts)
            r1 = _find_cut(float(y + h), row_cuts)
            c0 = _find_cut(float(x),     col_cuts)
            c1 = _find_cut(float(x + w), col_cuts)
            raw.append((int(x), int(y), int(w), int(h), r0, r1, c0, c1))

        # Segunda pasada: validar spans contra celdas reales de la misma fila/columna.
        # Si colspan=2 pero en esa misma fila hay otra celda que empieza en c0+1,
        # entonces NO es un span real — es que los cortes están levemente desalineados.
        row_col_starts: set[tuple[int,int]] = {(r0, c0) for _,_,_,_, r0,_,c0,_ in raw}

        structured: list[CellBBox] = []
        for x, y, w, h, r0, r1, c0, c1 in raw:
            rowspan = max(1, r1 - r0)
            colspan = max(1, c1 - c0)

            # Validar colspan: si alguna celda real ocupa (r0, c0+dc) para dc in 1..colspan-1
            # entonces esas columnas no están cubiertas por span — reducir colspan
            if colspan > 1:
                for dc in range(1, colspan):
                    if (r0, c0 + dc) in row_col_starts:
                        colspan = dc
                        break

            # Validar rowspan: igual para filas
            if rowspan > 1:
                for dr in range(1, rowspan):
                    if (r0 + dr, c0) in row_col_starts:
                        rowspan = dr
                        break

            structured.append(CellBBox(
                row=r0, col=c0,
                x=x, y=y, w=w, h=h,
                rowspan=rowspan, colspan=colspan,
            ))

        n_rows = max((cb.row + cb.rowspan for cb in structured), default=1)
        n_cols = max((cb.col + cb.colspan for cb in structured), default=1)

        return structured, n_rows, n_cols

    # ─────────────────────────────────────────────────────────────
    # OCR — privado
    # ─────────────────────────────────────────────────────────────

    def _preprocess_cell(
        self,
        image: "Image.Image",
        cell: CellBBox,
        tmp: Path,
        img_w: int,
        img_h: int,
    ) -> Path | None:
        """
        Recorta y preprocesa una celda. Devuelve el Path del PNG listo para OCR,
        o None si la celda es demasiado pequeña para procesar.

        Todo CPU/PIL/OpenCV — no toca el modelo en absoluto.

        Pasos:
          1. Crop exacto desde la imagen de página (sin padding extra).
          2. Blanquear franja de BORDER_BLANK px en cada lado: elimina los
             píxeles del borde de tabla sin afectar el texto interior.
          3. CLAHE local solo si el fondo es gris/sombreado (encabezados):
             normaliza contraste sin degradar celdas blancas normales.
          4. Padding blanco de 10px: evita que el OCR confunda el límite
             de imagen con un carácter.
          5. Upscale si la celda es demasiado pequeña para el detector.
        """
        from PIL import Image as PILImage
        cv2 = self._cv2

        # ── 1. Crop exacto ───────────────────────────────────────────────────
        x1 = max(cell.x, 0);  y1 = max(cell.y, 0)
        x2 = min(cell.x + cell.w, img_w)
        y2 = min(cell.y + cell.h, img_h)
        if x2 - x1 < 8 or y2 - y1 < 6:
            return None

        crop = image.crop((x1, y1, x2, y2))
        cw, ch = crop.size

        if cv2 is not None:
            import numpy as _np

            img_arr = _np.array(crop.convert("RGB"))

            # ── 2. Blanquear franja de borde (líneas de tabla) ───────────────
            BORDER_BLANK = 4
            if img_arr.shape[0] > BORDER_BLANK * 3 and img_arr.shape[1] > BORDER_BLANK * 3:
                img_arr[:BORDER_BLANK,  :, :] = 255   # top
                img_arr[-BORDER_BLANK:, :, :] = 255   # bottom
                img_arr[:, :BORDER_BLANK,  :] = 255   # left
                img_arr[:, -BORDER_BLANK:, :] = 255   # right

            # ── 3. CLAHE solo para fondos grises (encabezados sombreados) ────
            gray = cv2.cvtColor(img_arr, cv2.COLOR_RGB2GRAY)
            mh, mw = gray.shape
            cy0 = mh // 8;  cy1 = mh - mh // 8
            cx0 = mw // 8;  cx1 = mw - mw // 8
            if cy1 > cy0 and cx1 > cx0:
                center_mean = float(gray[cy0:cy1, cx0:cx1].mean())
            else:
                center_mean = 255.0

            if center_mean < 210:   # fondo gris → aplicar CLAHE
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
                gray  = clahe.apply(gray)
                img_arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

            # ── 4. Padding blanco ────────────────────────────────────────────
            OCR_PAD = 10
            padded = cv2.copyMakeBorder(
                img_arr, OCR_PAD, OCR_PAD, OCR_PAD, OCR_PAD,
                cv2.BORDER_CONSTANT, value=(255, 255, 255),
            )
            crop = PILImage.fromarray(padded, mode="RGB")
            cw, ch = crop.size

        else:
            # Sin OpenCV: solo padding blanco
            OCR_PAD = 10
            padded = PILImage.new("RGB", (cw + OCR_PAD * 2, ch + OCR_PAD * 2), (255, 255, 255))
            padded.paste(crop.convert("RGB"), (OCR_PAD, OCR_PAD))
            crop = padded
            cw, ch = crop.size

        # ── 5. Upscale si la celda es muy pequeña ───────────────────────────
        scale = 1.0
        if cw < self.min_ocr_side and ch < self.min_ocr_side // 2:
            scale = max(self.min_ocr_side / cw, (self.min_ocr_side // 2) / ch)
        if scale > 1.02:
            crop = crop.resize(
                (max(int(cw * scale), 1), max(int(ch * scale), 1)),
                resample=PILImage.LANCZOS,
            )

        cell_path = tmp / f"r{cell.row}_c{cell.col}_{cell.x}_{cell.y}.png"
        crop.save(str(cell_path))
        crop.close()
        return cell_path

    def _build_cells_grid(
        self,
        cell_texts: dict[tuple[int, int], str],
        table: DetectedTable,
        avg_row_h: float,   # mantenido por compatibilidad, ya no se usa para spans
        avg_col_w: float,   # ídem
        span_ratio: float = 1.8,   # ídem — parámetro legacy
    ) -> tuple[list[list[CellData]], bool]:
        """
        Construye el grid lógico de CellData usando los rowspan/colspan calculados
        geométricamente en _assign_row_col (almacenados en cada CellBBox).

        Ya no estima spans por ratio de altura media — los span vienen directamente
        de cuántos segmentos de la grilla real ocupa cada celda físicamente.
        """
        n_rows, n_cols = table.n_rows, table.n_cols
        grid: list[list[CellData]] = [
            [CellData() for _ in range(n_cols)] for _ in range(n_rows)
        ]
        has_spans = False

        # Procesar en orden top-left → bottom-right para respetar marcado de placeholders
        for cell in sorted(table.cells, key=lambda c: (c.row, c.col)):
            r, c = cell.row, cell.col
            if r >= n_rows or c >= n_cols:
                continue

            # Si ya fue marcado como placeholder por un span anterior, saltar
            if grid[r][c].is_placeholder:
                continue

            rowspan = max(1, cell.rowspan)
            colspan = max(1, cell.colspan)

            # Clamp a límites de la tabla
            rowspan = min(rowspan, n_rows - r)
            colspan = min(colspan, n_cols - c)

            text = cell_texts.get((r, c), "")
            grid[r][c] = CellData(text=text, rowspan=rowspan, colspan=colspan)

            if rowspan > 1 or colspan > 1:
                has_spans = True
                # Marcar celdas cubiertas como placeholder
                for dr in range(rowspan):
                    for dc in range(colspan):
                        if dr == 0 and dc == 0:
                            continue
                        tr, tc = r + dr, c + dc
                        if tr < n_rows and tc < n_cols:
                            grid[tr][tc] = CellData(is_placeholder=True)

        return grid, has_spans