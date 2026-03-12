# doc-ocr

Pipeline de extracción estructural de documentos PDF escaneados. Convierte resoluciones, normativas y documentos legales en texto estructurado, Markdown navegable y JSON jerárquico — preservando el orden de lectura exacto y las tablas con su estructura original.

---

## Cómo funciona

El pipeline detecta primero la geometría del documento antes de llamar al modelo OCR. Esto significa que el modelo nunca ve una página completa — solo ve las regiones que ya fueron identificadas como texto o las celdas exactas de cada tabla.

```
PDF
 └─▶ Páginas PNG (pdf2image, 300 DPI)
      └─▶ Por cada página:
           ├─▶ TableLineDetector (OpenCV morfológico)
           │    └─▶ Celdas recortadas → OCR batch → TableStructure
           └─▶ TextRegionDetector (OpenCV morfológico)
                └─▶ Regiones recortadas → OCR → párrafos de texto
 └─▶ Stream ordenado por (página, Y)
      └─▶ Markdown + JSON
```

Para PDFs con texto vectorial embebido el pipeline usa `pdfplumber` directamente, sin conversión a imagen ni OCR.

---

## Requisitos

- Docker con NVIDIA Container Toolkit
- GPU NVIDIA con soporte CUDA 12.3
- Driver ≥ 525

---

## Uso rápido

```bash
# Construir la imagen (solo la primera vez o tras cambios)
docker compose build

# Procesar un documento
docker compose run --rm ocr data/documento.pdf -o data/output/

# Solo páginas específicas
docker compose run --rm ocr data/documento.pdf --pages 1 2 3 -o data/output/

# Forzar modo OCR aunque el PDF sea vectorial
docker compose run --rm ocr data/documento.pdf --mode ocr

# Guardar imágenes de debug con detecciones dibujadas
docker compose run --rm ocr data/documento.pdf --save-images
```

Los modelos de PaddleOCR se descargan automáticamente la primera vez que el contenedor arranca y quedan persistidos en el volumen `ocr_models`. Los siguientes arranques son inmediatos.

---

## Opciones CLI

| Argumento | Default | Descripción |
|---|---|---|
| `pdf` | — | Ruta al PDF de entrada |
| `-o`, `--output` | `output` | Directorio de salida |
| `--dpi` | `300` | Resolución para conversión PDF → imagen |
| `--mode` | `auto` | `auto` · `native` (pdfplumber) · `ocr` (forzar OCR) |
| `--pages N [N ...]` | todas | Páginas a procesar en base 1 |
| `--min-conf` | `0.45` | Confianza mínima OCR `[0.0–1.0]` |
| `--save-images` | off | Guarda PNGs con detecciones dibujadas |
| `--tensorrt` | off | Activa TensorRT (requiere instalación previa) |
| `--no-gpu` | off | Fuerza ejecución en CPU |
| `-v`, `--verbose` | off | Logs de depuración |

---

## Salidas

Por cada documento procesado se generan tres archivos en el directorio de salida:

| Archivo | Descripción |
|---|---|
| `<nombre>.md` | Markdown con tablas GFM intercaladas en su posición exacta |
| `<nombre>.json` | Estructura jerárquica completa serializada |
| `<nombre>_ocr.txt` | Texto plano por página, útil para depuración |

Con `--save-images` se añade un directorio `images/` con:
- `page_NNN_detection.png` — celdas de tabla detectadas
- `page_NNN_text_regions.png` — regiones de texto detectadas

---

## Estructura del proyecto

```
├── main.py                 # CLI
├── pipeline.py             # Orquestador principal
├── engine.py               # Wrapper PaddleOCR (PP-OCRv5 server)
├── table_detector.py       # Detección geométrica de tablas + OCR batch
├── text_region_detector.py # Detección de regiones de texto
├── pdf_converter.py        # PDF → PNG página a página
├── native_extractor.py     # Extracción nativa para PDFs vectoriales
├── schemas.py              # Modelos de datos (DocumentStructure, TableStructure…)
├── markdown_renderer.py    # Renderizador Markdown / HTML para tablas con spans
├── json_writer.py          # Serializador JSON
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Volúmenes

| Volumen | Ruta en contenedor | Propósito |
|---|---|---|
| `./data` | `/app/data` | Documentos de entrada y salida |
| `ocr_models` | `/app/models` | Modelos PaddleOCR persistidos |

---

## Motor OCR

Usa **PP-OCRv5 server** (detección + reconocimiento) vía PaddleOCR 3.x sobre PaddlePaddle GPU 3.1.0 con CUDA 12.3.

El procesamiento es región-first: el detector morfológico (OpenCV) identifica las zonas de interés y el modelo OCR solo procesa esos recortes. Las celdas de tabla se envían al modelo en batch por tabla, no una a una.