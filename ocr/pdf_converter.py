"""
Convierte un PDF a imagenes PNG de alta resolucion para OCR.
Requiere: pip install pdf2image  +  poppler instalado en el sistema.
"""

from __future__ import annotations
import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .preprocessor import ImagePreprocessor

log = logging.getLogger(__name__)


class PDFConverter:
    """Convierte PDF a lista de PNGs usando pdf2image + poppler."""

    def __init__(self, dpi: int = 300, preprocessor: "ImagePreprocessor | None" = None):
        self.dpi = dpi
        self.preprocessor = preprocessor

    def convert(self, pdf_path: str, out_dir: str) -> list[str]:
        """
        Convierte todas las paginas del PDF a PNG procesando UNA PAGINA A LA VEZ.

        convert_from_path() sin first_page/last_page carga todo el PDF en RAM
        de golpe: para 121 paginas a 300 DPI son ~3 GB de objetos PIL simultaneos.
        Esta version usa pdfinfo para conocer el total de paginas y luego convierte
        cada una individualmente, manteniendo RAM constante (~26 MB por pagina).

        Args:
            pdf_path: Ruta al archivo PDF.
            out_dir:  Directorio donde guardar los PNGs.

        Returns:
            Lista de rutas a las imagenes generadas, en orden de pagina.
        """
        try:
            from pdf2image import convert_from_path
            from pdf2image.pdf2image import pdfinfo_from_path
        except ImportError:
            raise ImportError(
                "Instala: pip install pdf2image\n"
                "Linux:   sudo apt-get install -y poppler-utils\n"
                "macOS:   brew install poppler"
            )

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Obtener numero de paginas sin cargar ninguna imagen en RAM
        try:
            n_pages = pdfinfo_from_path(pdf_path)["Pages"]
        except Exception as e:
            log.warning(f"pdfinfo fallo ({e}), convirtiendo todo de golpe como fallback...")
            return self._convert_all_at_once(pdf_path, out, convert_from_path)

        log.info(f"Convirtiendo PDF a PNG  (DPI={self.dpi}, {n_pages} paginas, una a la vez)...")

        paths: list[str] = []
        for i in range(1, n_pages + 1):
            page_list = convert_from_path(
                pdf_path,
                dpi=self.dpi,
                first_page=i,
                last_page=i,
            )
            if not page_list:
                log.warning(f"  Pagina {i} no genero imagen, omitida.")
                continue

            page = page_list[0]
            if self.preprocessor is not None:
                page = self.preprocessor.process(page)

            dest = out / f"page_{i:03d}.png"
            page.save(str(dest), "PNG")
            page.close()          # liberar RAM inmediatamente
            paths.append(str(dest))
            log.info(f"  Guardada pagina {i:>3}/{n_pages}")

        return paths

    def _convert_all_at_once(self, pdf_path: str, out: Path, convert_from_path) -> list[str]:
        """Fallback: conversion tradicional en memoria (solo si pdfinfo no esta disponible)."""
        log.info(f"Convirtiendo PDF a PNG  (DPI={self.dpi}, modo fallback)...")
        pages = convert_from_path(pdf_path, dpi=self.dpi)
        paths: list[str] = []
        for i, page in enumerate(pages, 1):
            if self.preprocessor is not None:
                page = self.preprocessor.process(page)
            dest = out / f"page_{i:03d}.png"
            page.save(str(dest), "PNG")
            page.close()
            paths.append(str(dest))
            log.info(f"  Guardada pagina {i:>3}/{len(pages)}")
        return paths