"""
Detección de regiones de texto (párrafos) mediante morfología OpenCV.

Estrategia (adaptada de diagnosis2.py):
  1. Binarización con umbral alto (solo tinta oscura).
  2. Enmascarar zonas de tabla ya detectadas + grilla morfológica.
  3. Dilatación horizontal estrecha → unir caracteres en líneas.
  4. Cierre vertical → unir trazos rotos.
  5. Dilatación amplia (H+V) → agrupar líneas en párrafos.
  6. findContours(RETR_EXTERNAL) → filtrar por dimensiones mínimas.
  7. Retornar regiones ordenadas de arriba a abajo.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class DetectedTextRegion:
    """Región de texto (párrafo) detectada geométricamente."""
    page: int
    region_id: int
    x: int
    y: int
    w: int
    h: int


class TextRegionDetector:
    """
    Detecta regiones de texto (párrafos) en imágenes de página usando
    morfología OpenCV. Excluye zonas de tabla ya detectadas.

    Los parámetros por defecto están calibrados para escaneos a 200 DPI
    de documentos legales colombianos.
    """

    def __init__(
        self,
        # Binarización
        binary_threshold: int = 200,
        # Líneas H+V para construir grilla a restar
        h_kernel_len: int = 60,
        v_kernel_len: int = 60,
        grid_dilate: int = 3,
        # Dilatación para unir caracteres en líneas
        line_dilation_w: int = 30,
        line_dilation_h: int = 1,
        line_close_h: int = 6,
        # Dilatación para agrupar líneas en párrafos
        para_dilation_w: int = 50,
        para_dilation_h: int = 30,
        # Filtros de párrafos
        min_para_width: int = 200,
        min_para_height: int = 20,
        # Padding para enmascarar tablas
        table_mask_padding: int = 10,
    ):
        self.binary_threshold = binary_threshold
        self.h_kernel_len = h_kernel_len
        self.v_kernel_len = v_kernel_len
        self.grid_dilate = grid_dilate
        self.line_dilation_w = line_dilation_w
        self.line_dilation_h = line_dilation_h
        self.line_close_h = line_close_h
        self.para_dilation_w = para_dilation_w
        self.para_dilation_h = para_dilation_h
        self.min_para_width = min_para_width
        self.min_para_height = min_para_height
        self.table_mask_padding = table_mask_padding
        self._cv2 = self._import_cv2()

    @staticmethod
    def _import_cv2():
        try:
            import cv2
            return cv2
        except ImportError:
            log.error("opencv-python-headless no encontrado.")
            return None

    # ── API pública ───────────────────────────────────────────────

    def detect(
        self,
        image: "Image.Image",
        page: int = 1,
        table_bboxes: list[tuple[int, int, int, int]] | None = None,
    ) -> list[DetectedTextRegion]:
        """
        Detecta regiones de texto (párrafos) excluyendo zonas de tabla.

        Args:
            image: Imagen PIL de la página completa.
            page: Número de página (1-based).
            table_bboxes: Lista de (x, y, w, h) de tablas detectadas.

        Returns:
            Lista de DetectedTextRegion ordenada por Y (arriba → abajo).
        """
        if self._cv2 is None:
            return []

        cv2 = self._cv2
        img_bgr = self._pil_to_bgr(image, cv2)
        img_h, img_w = img_bgr.shape[:2]

        # 1. Binarizar con umbral alto → solo tinta oscura
        text_bin = self._binarize_text(img_bgr, cv2)

        # 2. Enmascarar zonas de tabla (con padding)
        self._mask_tables(text_bin, table_bboxes or [], img_h, img_w)

        # 3. Construir grilla morfológica y restarla
        grid_mask = self._build_grid_mask(img_bgr, cv2)
        text_bin = cv2.subtract(text_bin, grid_mask)

        # 4. Dilatación horizontal → unir caracteres en líneas
        lk = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.line_dilation_w, self.line_dilation_h),
        )
        line_mask = cv2.dilate(text_bin, lk)

        # 5. Cierre vertical → unir trazos rotos
        ck = cv2.getStructuringElement(cv2.MORPH_RECT, (1, self.line_close_h))
        line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, ck)

        # 6. Dilatación amplia → agrupar líneas en párrafos
        pk = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (self.para_dilation_w, self.para_dilation_h),
        )
        para_mask = cv2.dilate(line_mask, pk)

        # 7. Encontrar contornos de párrafos
        contours, _ = cv2.findContours(
            para_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        regions: list[DetectedTextRegion] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < self.min_para_width or h < self.min_para_height:
                continue
            regions.append(DetectedTextRegion(
                page=page, region_id=0, x=x, y=y, w=w, h=h,
            ))

        # Ordenar por Y (arriba → abajo) y asignar IDs
        regions.sort(key=lambda r: r.y)
        for i, r in enumerate(regions):
            r.region_id = i

        log.debug(f"p.{page}: {len(regions)} regiones de texto detectadas")
        return regions

    def save_debug_image(
        self,
        image: "Image.Image",
        regions: list[DetectedTextRegion],
        table_bboxes: list[tuple[int, int, int, int]] | None,
        path: str | Path,
    ) -> None:
        """Guarda imagen con regiones de texto y tablas dibujadas."""
        if self._cv2 is None:
            return
        cv2 = self._cv2
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        debug = self._pil_to_bgr(image, cv2)

        # Tablas en verde
        for tx, ty, tw, th in (table_bboxes or []):
            cv2.rectangle(debug, (tx, ty), (tx + tw, ty + th), (0, 200, 0), 3)

        # Regiones de texto en marrón/azul
        for r in regions:
            cv2.rectangle(debug, (r.x, r.y), (r.x + r.w, r.y + r.h), (10, 90, 150), 2)
            label = f"Par.{r.region_id}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label, font, 0.55, 1)
            lx, ly = r.x + 4, r.y - 6
            cv2.rectangle(debug, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2), (0, 0, 0), -1)
            cv2.putText(debug, label, (lx, ly), font, 0.55, (10, 90, 150), 1, cv2.LINE_AA)

        cv2.imwrite(str(path), debug)
        log.info(f"Debug regiones texto → {path}")

    # ── Privados ──────────────────────────────────────────────────

    @staticmethod
    def _pil_to_bgr(image: "Image.Image", cv2) -> np.ndarray:
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    def _binarize_text(self, img_bgr: np.ndarray, cv2) -> np.ndarray:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(
            gray, self.binary_threshold, 255, cv2.THRESH_BINARY_INV,
        )
        return binary

    def _mask_tables(
        self,
        binary: np.ndarray,
        table_bboxes: list[tuple[int, int, int, int]],
        img_h: int,
        img_w: int,
    ) -> None:
        """Pone a cero las zonas de tabla (con padding) en el binario."""
        p = self.table_mask_padding
        for tx, ty, tw, th in table_bboxes:
            y1 = max(0, ty - p)
            y2 = min(img_h, ty + th + p)
            x1 = max(0, tx - p)
            x2 = min(img_w, tx + tw + p)
            binary[y1:y2, x1:x2] = 0

    def _build_grid_mask(self, img_bgr: np.ndarray, cv2) -> np.ndarray:
        """Construye máscara de líneas H+V (grilla de tablas) para restarla."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        _, binary = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY_INV)

        h_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (self.h_kernel_len, 1))
        h_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_ker)

        v_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (1, self.v_kernel_len))
        v_mask = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_ker)

        d = self.grid_dilate
        ker = cv2.getStructuringElement(cv2.MORPH_RECT, (d, d))
        h_mask = cv2.dilate(h_mask, ker)
        v_mask = cv2.dilate(v_mask, ker)

        return cv2.add(h_mask, v_mask)
