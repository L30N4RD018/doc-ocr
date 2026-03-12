"""
Wrapper sobre PaddleOCR 3.x para documentos legales en español.

Estructura de resultado en 3.x (por página):
  result[page_idx] = {
      "rec_texts":  [str, ...],
      "rec_scores": [float, ...],
      "rec_polys":  [array([[x,y],[x,y],[x,y],[x,y]]), ...]
  }

Parámetros restaurados a los valores originales estables (~2.8 GB VRAM).
Los cambios de mejora están únicamente en table_detector.py (CPU/OpenCV)
y en extract_blocks_batch() (inferencia en batch para celdas de tabla).

Si en el futuro se quiere aprovechar el margen hasta 4 GB, hacerlo de forma
incremental midiendo VRAM con nvidia-smi tras cada cambio:
  Paso 1: text_det_limit_side_len 1536 → 1664  (+~0.15 GB)
  Paso 2: text_recognition_batch_size 8 → 10   (+~0.10 GB)
  Paso 3: FLAGS_fraction 0.6 → 0.65            (solo afecta al pool)
"""

from __future__ import annotations
import contextlib
import logging
import os
import numpy as np

os.environ.setdefault("PADDLEX_HOME", "/app/models")           # directorio de modelos pre-descargados
os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.40")  # 6GB × 0.40 = 2.4 GB pool — deja 3.6 GB de margen
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("GLOG_logtostderr", "0")
os.environ.setdefault("PADDLE_DISABLE_SIGNAL_HANDLER", "1")

for _n in ("paddleocr", "paddlex", "ppocr", "paddle", "ppcls", "ppdet"):
    logging.getLogger(_n).setLevel(logging.ERROR)

log = logging.getLogger(__name__)


@contextlib.contextmanager
def _suppress_output():
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    os.dup2(devnull_fd, 1)
    os.dup2(devnull_fd, 2)
    try:
        yield
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(devnull_fd)
        os.close(saved_out)
        os.close(saved_err)


class OCREngine:

    def __init__(self, use_gpu: bool = True, use_tensorrt: bool = False):
        try:
            from paddleocr import PaddleOCR
        except ImportError:
            raise ImportError("pip install paddleocr paddlepaddle-gpu")

        log.info("Cargando modelos PaddleOCR (esto puede tardar la primera vez)…")
        with _suppress_output():
            self._engine = PaddleOCR(
                text_detection_model_name="PP-OCRv5_server_det",
                text_recognition_model_name="PP-OCRv5_server_rec",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                text_det_thresh=0.25,
                text_det_box_thresh=0.5,
                text_det_unclip_ratio=1.5,
                text_det_limit_side_len=1536,
                text_det_limit_type="max",
                text_rec_score_thresh=0.0,
                # batch_size=1 para llamadas individuales (página completa / región de texto).
                # Para celdas de tabla se usa extract_blocks_batch() que agrupa todos los
                # crops de una tabla en una sola llamada a predict(), eliminando el overhead
                # de N roundtrips al modelo sin aumentar VRAM (los crops son pequeños).
                text_recognition_batch_size=1,
            )
        log.info("Modelos listos (PP-OCRv5 server — parámetros originales estables)")

    # ──────────────────────────────────────────────────────────────

    def extract_blocks(self, image_path: str, min_conf: float = 0.60) -> list[dict]:
        """
        OCR sobre una sola imagen (página completa o recorte de región).
        Devuelve bloques ordenados en orden de lectura.
        """
        results = list(self._engine.predict(input=image_path))
        if not results or not results[0]:
            return []

        return self._parse_result(results[0], min_conf)

    def extract_blocks_batch(
        self,
        image_paths: list[str],
        min_conf: float = 0.60,
    ) -> list[list[dict]]:
        """
        OCR sobre múltiples imágenes en una sola llamada a predict().

        PaddleOCR 3.x acepta una lista en input= y procesa todas las imágenes
        en el mismo batch de detección + reconocimiento, devolviendo resultados
        en el mismo orden que image_paths.

        Usar esto para las celdas de tabla elimina el overhead de N llamadas
        independientes (cada una con su propio setup de sesión GPU) sin
        incrementar el pico de VRAM, ya que los crops de celda son pequeños
        comparados con una página completa.

        Args:
            image_paths: Lista de rutas a los PNGs ya preprocesados.
            min_conf:    Umbral mínimo de confianza para incluir un bloque.

        Returns:
            Lista paralela a image_paths. Cada elemento es la lista de bloques
            de esa imagen (puede ser [] si no se detectó texto).
        """
        if not image_paths:
            return []

        results = list(self._engine.predict(input=image_paths))

        all_blocks: list[list[dict]] = []
        for result in results:
            if not result:
                all_blocks.append([])
                continue
            all_blocks.append(self._parse_result(result, min_conf))

        # Garantizar longitud paralela aunque predict() devuelva menos resultados
        while len(all_blocks) < len(image_paths):
            all_blocks.append([])

        return all_blocks

    # ──────────────────────────────────────────────────────────────

    def _parse_result(self, page: dict, min_conf: float) -> list[dict]:
        """
        Convierte un resultado crudo de predict() en lista de bloques normalizados.
        Reutilizado por extract_blocks() y extract_blocks_batch().
        """
        texts  = page.get("rec_texts",  [])
        scores = page.get("rec_scores", [])
        polys  = page.get("rec_polys",  [])

        raw: list[dict] = []
        for text, conf, poly in zip(texts, scores, polys):
            if conf < min_conf or len(text.strip()) < 1:
                continue
            pts = np.array(poly)
            xs, ys = pts[:, 0], pts[:, 1]
            raw.append({
                "text":       text.strip(),
                "bbox":       poly.tolist(),
                "confidence": round(float(conf), 4),
                "x":          float(xs.min()),
                "y":          float(ys.min()),
                "w":          float(xs.max() - xs.min()),
                "h":          float(ys.max() - ys.min()),
            })

        return self._sort_by_reading_order(raw)

    def _sort_by_reading_order(self, blocks: list[dict]) -> list[dict]:
        if not blocks:
            return blocks
        avg_h = sum(b["h"] for b in blocks) / len(blocks)
        tol = max(avg_h * 0.6, 8)
        sorted_blocks = sorted(blocks, key=lambda b: b["y"])

        rows: list[list[dict]] = []
        current = [sorted_blocks[0]]
        ref_y = sorted_blocks[0]["y"]

        for b in sorted_blocks[1:]:
            if abs(b["y"] - ref_y) <= tol:
                current.append(b)
            else:
                rows.append(sorted(current, key=lambda b: b["x"]))
                current = [b]
                ref_y = b["y"]
        rows.append(sorted(current, key=lambda b: b["x"]))
        return [b for row in rows for b in row]

    # ──────────────────────────────────────────────────────────────

    def page_to_text(self, image_path: str, min_conf: float = 0.60) -> str:
        blocks = self.extract_blocks(image_path, min_conf)
        if not blocks:
            return ""

        avg_h = sum(b["h"] for b in blocks) / len(blocks)
        tol = max(avg_h * 0.6, 8)
        lines: list[str] = []
        current_line: list[str] = []
        ref_y = blocks[0]["y"]

        for b in blocks:
            if abs(b["y"] - ref_y) <= tol:
                current_line.append(b["text"])
            else:
                lines.append("  ".join(current_line))
                current_line = [b["text"]]
                ref_y = b["y"]
        if current_line:
            lines.append("  ".join(current_line))

        return "\n".join(lines)

    # ──────────────────────────────────────────────────────────────

    def extract_table(
        self,
        image_path: str,
        col_headers: list[str] | None = None,
        min_conf: float = 0.55,
    ) -> list[dict]:
        blocks = self.extract_blocks(image_path, min_conf)
        if not blocks:
            return []

        avg_h = sum(b["h"] for b in blocks) / len(blocks)
        tol = max(avg_h * 0.7, 10)
        rows_raw: list[list[dict]] = []
        current: list[dict] = []
        ref_y = blocks[0]["y"]

        for b in sorted(blocks, key=lambda b: b["y"]):
            if abs(b["y"] - ref_y) <= tol:
                current.append(b)
            else:
                rows_raw.append(sorted(current, key=lambda b: b["x"]))
                current = [b]
                ref_y = b["y"]
        if current:
            rows_raw.append(sorted(current, key=lambda b: b["x"]))

        if len(rows_raw) < 2:
            return []

        page_w = int(max(b["x"] + b["w"] for b in blocks)) + 1
        hist = [0] * page_w
        for b in blocks:
            for xi in range(int(b["x"]), min(int(b["x"] + b["w"]), page_w)):
                hist[xi] += 1

        threshold = max(hist) * 0.08
        col_starts = [0]
        in_gap = True
        for xi, cnt in enumerate(hist):
            if in_gap and cnt > threshold:
                col_starts.append(xi)
                in_gap = False
            elif not in_gap and cnt <= threshold:
                in_gap = True

        col_starts = sorted(set(col_starts))
        if len(col_starts) < 2:
            col_starts = [int(page_w * f) for f in (0, 0.25, 0.5, 0.75)]

        n_cols = len(col_starts)
        headers = list(col_headers or [f"col_{i+1}" for i in range(n_cols)])
        while len(headers) < n_cols:
            headers.append(f"col_{len(headers)+1}")
        headers = headers[:n_cols]

        def col_of(x: float) -> int:
            idx = 0
            for ci, cx in enumerate(col_starts):
                if x >= cx:
                    idx = ci
            return min(idx, n_cols - 1)

        table: list[dict] = []
        for row in rows_raw[1:]:
            cells: dict[str, list[str]] = {h: [] for h in headers}
            for b in row:
                cells[headers[col_of(b["x"])]].append(b["text"])
            row_dict = {h: " ".join(v).strip() for h, v in cells.items()}
            if any(v for v in row_dict.values()):
                table.append(row_dict)

        return table