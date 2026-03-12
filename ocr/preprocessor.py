"""
Preprocesamiento de imágenes de página para mejorar la calidad del OCR.

Cambio respecto a la versión anterior:
  - La binarización YA NO se aplica por defecto.
    PaddleOCR v3 (PP-OCRv5) procesa imágenes RGB o escala de grises directamente
    con su propia normalización interna. Binarizar antes del OCR:
      a) Destruye información de contraste que el modelo usa para separar
         caracteres de fondo de forma más robusta.
      b) En escaneos de alta calidad (> 300 DPI) introduce artefactos de
         umbral alrededor de caracteres finos (serifs, tildes).
    La binarización solo se usa internamente en TableLineDetector para la
    detección morfológica de líneas.

  - Deskew off por defecto: en escaneos industriales la alineación es precisa
    y el deskew puede introducir interpolación que degrada texto fino.

  - Denoising off por defecto para escaneos de alta calidad: el median blur
    puede eliminar puntos de puntuación o diacríticos en fuentes pequeñas.
    Activar solo si el escáner produce ruido de sal/pimienta visible.

Pasos disponibles (todos opcionales):
  1. Deskew       — corrige inclinación (±max_skew_angle)
  2. Denoising    — median blur 3×3 para ruido de sal/pimienta
"""

from __future__ import annotations
import logging

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Preprocesa una imagen PIL antes de pasarla al motor OCR.

    Args:
        deskew:         Corregir inclinación de la página. Default False.
        denoise:        Median blur 3×3. Útil solo en scans ruidosos. Default False.
        max_skew_angle: Ángulo máximo de corrección en grados. Default 10.0.
    """

    def __init__(
        self,
        deskew: bool = False,
        denoise: bool = False,
        max_skew_angle: float = 10.0,
    ):
        self.deskew = deskew
        self.denoise = denoise
        self.max_skew_angle = max_skew_angle
        self._cv2 = self._import_cv2()

    @staticmethod
    def _import_cv2():
        try:
            import cv2
            return cv2
        except ImportError:
            log.warning(
                "opencv-python-headless no instalado — preprocesamiento omitido. "
                "Instala con: pip install opencv-python-headless"
            )
            return None

    def process(self, image: Image.Image) -> Image.Image:
        """
        Aplica el pipeline de preprocesamiento a una imagen PIL.

        Para escaneos de alta calidad con PaddleOCR v3, lo más beneficioso
        es NO transformar la imagen y pasarla tal cual. Este método solo
        aplica las transformaciones que estén explícitamente activadas.

        Returns:
            Imagen PIL (RGB si no hay transformaciones, L si se aplica deskew/denoise).
        """
        if self._cv2 is None:
            return image

        # Si no hay nada que hacer, devolver la imagen original sin tocarla
        if not self.deskew and not self.denoise:
            return image

        cv2 = self._cv2
        img = np.array(image.convert("RGB"))
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        if self.denoise:
            gray = cv2.medianBlur(gray, 3)

        if self.deskew:
            gray = self._deskew(gray, cv2)

        return Image.fromarray(gray, mode="L")

    def _deskew(self, gray: np.ndarray, cv2) -> np.ndarray:
        """Detecta inclinación con minAreaRect y rota para corregirla."""
        inverted = cv2.bitwise_not(gray)
        _, thresh = cv2.threshold(
            inverted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        coords = np.column_stack(np.where(thresh > 0))
        if len(coords) < 200:
            return gray

        coords_xy = coords[:, ::-1].astype(np.float32)
        angle = cv2.minAreaRect(coords_xy)[-1]
        if angle < -45:
            angle += 90

        if abs(angle) > self.max_skew_angle:
            log.debug(f"Deskew: ángulo {angle:.1f}° excede límite {self.max_skew_angle}°, omitido")
            return gray

        h, w = gray.shape
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            gray, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        log.debug(f"Deskew: corregido {angle:.2f}°")
        return rotated