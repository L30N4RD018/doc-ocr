#!/usr/bin/env python3
"""
Verificación del riesgo R1: ¿acepta PaddleOCR 3.x arrays numpy en predict()?

Todo el tramo de eliminación de I/O (Fase 1.2 del plan) depende de esto.
`predict(input=)` acepta rutas de fichero por contrato público; el soporte de
np.ndarray es comportamiento de PaddleX, no documentado en paddleocr, y podría
no estar en el wheel publicado para paddlepaddle-gpu 3.1.0.

Este script recorta N franjas de la primera página de un PDF y compara, para
cada una, el resultado de pasar la ruta del PNG contra el de pasar el array en
memoria (en BGR, la convención de cv2 que espera PaddleX).

Uso (dentro del contenedor; --build porque el script llega a la imagen con
COPY, compose solo monta ./data):
    docker compose run --rm --build --entrypoint python3.11 ocr \
        scripts/verify_ndarray_input.py data/documento.pdf --crops 20

Salida: OK si texto y confianza coinciden en todos los recortes.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# El script vive en scripts/: sin esto `import ocr` falla al ejecutarlo por ruta.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Las confianzas salen redondeadas a 4 decimales; la GPU no es bit-determinista.
CONF_TOLERANCE = 1e-3


def _blocks_match(a: list[dict], b: list[dict]) -> bool:
    if [x["text"] for x in a] != [x["text"] for x in b]:
        return False
    return all(
        abs(x["confidence"] - y["confidence"]) <= CONF_TOLERANCE
        for x, y in zip(a, b)
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", help="PDF de prueba (se usa su primera página)")
    ap.add_argument("--crops", type=int, default=20, help="recortes a comparar")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-gpu", action="store_true")
    args = ap.parse_args()

    from pdf2image import convert_from_path

    from ocr import OCREngine

    print(f"Convirtiendo primera página a {args.dpi} DPI…")
    pages = convert_from_path(args.pdf, dpi=args.dpi, first_page=1, last_page=1)
    if not pages:
        print("ERROR: el PDF no produjo páginas", file=sys.stderr)
        return 2

    page = pages[0].convert("RGB")
    w, h = page.size

    with tempfile.TemporaryDirectory(prefix="verify_ndarray_") as tmp_dir:
        tmp = Path(tmp_dir)

        # Franjas horizontales: cualquier página tiene texto repartido verticalmente.
        band_h = max(h // args.crops, 32)
        crops: list[tuple[str, np.ndarray]] = []
        for i in range(args.crops):
            y1 = i * band_h
            y2 = min(y1 + band_h, h)
            if y2 - y1 < 16:
                break
            crop = page.crop((0, y1, w, y2))
            path = tmp / f"crop_{i:03d}.png"
            crop.save(str(path))
            # PIL da RGB; PaddleX interpreta los ndarray como BGR (cv2).
            bgr = np.ascontiguousarray(np.array(crop)[:, :, ::-1])
            crops.append((str(path), bgr))

        print(f"Comparando {len(crops)} recortes: ruta vs np.ndarray\n")
        engine = OCREngine(use_gpu=not args.no_gpu)

        mismatches = 0
        for i, (path, arr) in enumerate(crops):
            from_path = engine.extract_blocks(path, min_conf=0.0)

            try:
                from_array = engine.extract_blocks(arr, min_conf=0.0)
            except Exception as exc:
                print(f"FALLO DURO: predict() rechaza np.ndarray → {type(exc).__name__}: {exc}")
                print("\nR1 CONFIRMADO: hay que mantener el fallback a tempfile.")
                return 1

            if not _blocks_match(from_path, from_array):
                mismatches += 1
                print(f"  [{i:03d}] DIFIERE")
                for label, blocks in (("ruta  ", from_path), ("array ", from_array)):
                    text = " ".join(b["text"] for b in blocks)
                    confs = ", ".join(f"{b['confidence']:.4f}" for b in blocks[:6])
                    print(f"        {label}: {text[:90]}")
                    print(f"        {' ' * 6}  conf [{confs}]")

    print()
    if mismatches == 0:
        print(f"OK — {len(crops)}/{len(crops)} recortes idénticos (texto y confianza).")
        print("R1 descartado: se puede eliminar el I/O de la Fase 1.2.")
        return 0

    print(f"{mismatches}/{len(crops)} recortes difieren.")
    print("R1 PARCIAL: predict() acepta arrays pero no da resultado equivalente.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
