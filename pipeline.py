"""
Orquestador del pipeline completo:
  PDF → PNGs → detección geométrica (tablas + regiones de texto) → OCR → MD/JSON

Flujo OCR (región-first):
  Para cada página se construye un stream ordenado por Y:
    - Tablas bordeadas   → OCR celda a celda → TableStructure
    - Regiones de texto  → recortar región → OCR → párrafo de texto
  Las regiones ya están ordenadas top→bottom por el detector.
  Fallback: si no se detectan regiones de texto en una página, OCR de
  página completa excluyendo zonas de tabla.

  Se elimina: classify_blocks, table_row, fallback de cobertura,
  reclasificación post-OCR y todo el flujo heurístico.
"""

from __future__ import annotations
import logging
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Optional
from PIL import Image

from ocr import OCREngine, PDFConverter
from output import JSONWriter, MarkdownRenderer
from models import DocumentStructure, Section, RawBlock, TableStructure
from detector import TableLineDetector, TextRegionDetector
from extractors import (
    is_vectorial_pdf,
    extract_native,
    clean_blocks,
    blocks_to_text,
    build_document,
)
from detector import classify_blocks, detect_columns, reorder_for_columns

log = logging.getLogger(__name__)


class ResolutionPipeline:
    """
    Ejecuta el pipeline de extracción de principio a fin.

    Salidas en ``output_dir/``:
    - ``<nombre>_ocr.txt`` — texto crudo por página (útil para depurar)
    - ``<nombre>.json``    — estructura jerárquica del documento
    - ``<nombre>.md``      — Markdown navegable con tablas
    """

    def __init__(
        self,
        dpi: int = 200,
        use_gpu: bool = True,
        use_tensorrt: bool = False,
        min_confidence: float = 0.45,
        detect_bordered_tables: bool = True,
    ):
        self.min_conf = min_confidence
        self.save_images = False
        self.detect_bordered_tables = detect_bordered_tables
        self.converter = PDFConverter(dpi=dpi, preprocessor=None)
        self.ocr = OCREngine(use_gpu=use_gpu, use_tensorrt=use_tensorrt)
        self.table_detector = TableLineDetector() if detect_bordered_tables else None
        self.text_region_detector = TextRegionDetector()
        self.json_writer = JSONWriter()
        self.md_renderer = MarkdownRenderer()

    # ------------------------------------------------------------------

    def run(
        self,
        pdf_path: str,
        output_dir: str = "output",
        pages: Optional[list[int]] = None,
        save_images: bool = False,
        mode: str = "auto",
    ) -> DocumentStructure:
        self.save_images = save_images
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pdf_name = Path(pdf_path).stem

        if mode == "native":
            log.info("Modo forzado: extracción nativa (pdfplumber)")
            return self._run_native(pdf_path, pdf_name, out, pages)

        if mode == "ocr":
            log.info("Modo forzado: pipeline OCR completo")
        else:
            log.info("Detectando tipo de PDF (vectorial vs escaneado)…")
            if is_vectorial_pdf(pdf_path):
                return self._run_native(pdf_path, pdf_name, out, pages)
            log.info("PDF escaneado detectado — usando pipeline OCR completo")

        return self._run_ocr(pdf_path, pdf_name, out, pages, save_images)

    # ------------------------------------------------------------------
    # Rama OCR principal — flujo región-first
    # ------------------------------------------------------------------

    def _run_ocr(
        self,
        pdf_path: str,
        pdf_name: str,
        out: Path,
        pages: Optional[list[int]],
        save_images: bool,
    ) -> DocumentStructure:

        _tmp_dir  = tempfile.mkdtemp(prefix="ocr_pages_")
        _cell_dir = Path(tempfile.mkdtemp(prefix="ocr_cells_"))
        _crop_dir = Path(tempfile.mkdtemp(prefix="ocr_crops_"))

        # stream global: (page, y, kind, payload)
        # kind="text"  → payload: str
        # kind="table" → payload: TableStructure
        global_stream: list[tuple[int, float, str, object]] = []

        try:
            all_imgs = self.converter.convert(pdf_path, _tmp_dir)
            selected = self._filter_pages(all_imgs, pages)
            log.info(f"Páginas a procesar: {len(selected)}/{len(all_imgs)}")

            for page_num, img_path in selected:
                self._process_page(
                    page_num=page_num,
                    img_path=img_path,
                    global_stream=global_stream,
                    cell_dir=_cell_dir,
                    crop_dir=_crop_dir,
                    out=out,
                    save_images=save_images,
                )

            # Ordenar todo el documento por (página, Y)
            global_stream.sort(key=lambda x: (x[0], x[1]))

        finally:
            if save_images:
                images_out = out / "images"
                images_out.mkdir(parents=True, exist_ok=True)
                selected_paths = {img_path for _, img_path in selected}
                for p in Path(_tmp_dir).glob("page_*.png"):
                    if str(p) in selected_paths:
                        shutil.copy2(str(p), str(images_out / p.name))
                log.info(f"Imágenes guardadas en {images_out}/")
            shutil.rmtree(_tmp_dir, ignore_errors=True)
            shutil.rmtree(str(_cell_dir), ignore_errors=True)
            shutil.rmtree(str(_crop_dir), ignore_errors=True)

        # ── Construir estructura y serializar ──────────────────────
        doc = self._stream_to_document(global_stream)

        raw_text = "\n\n".join(
            str(payload)
            for _, _, kind, payload in global_stream
            if kind == "text"
        )
        (out / f"{pdf_name}_ocr.txt").write_text(raw_text, encoding="utf-8")
        self.json_writer.write(doc, out / f"{pdf_name}.json")
        self.md_renderer.write(doc, out / f"{pdf_name}.md")
        self._print_summary(doc)
        return doc

    # ------------------------------------------------------------------

    def _process_page(
        self,
        page_num: int,
        img_path: str,
        global_stream: list,
        cell_dir: Path,
        crop_dir: Path,
        out: Path,
        save_images: bool,
    ) -> None:
        """
        Procesa una página completa y añade sus items al global_stream.

        Orden de procesamiento por cada página:
          1. Detectar tablas bordeadas → OCR celda a celda.
          2. Detectar regiones de texto (excluyendo zonas de tabla).
          3. OCR por región (crop + page_to_text).
             Si no hay regiones → OCR página completa como fallback.
          4. Añadir todo al stream con su Y real.
        """
        with Image.open(img_path) as image:
            image.load()
            img_w, img_h = image.size

            # ── 1. Tablas ──────────────────────────────────────────
            table_bboxes: list[tuple] = []
            tables_found: list[tuple[float, TableStructure]] = []

            if self.table_detector is not None:
                detected = self.table_detector.detect(image, page=page_num)

                if save_images:
                    debug_dir = out / "images"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    self.table_detector.save_debug_image(
                        image, detected,
                        debug_dir / f"page_{page_num:03d}_detection.png",
                    )

                for dt in detected:
                    if dt.y < img_h * 0.03:
                        log.debug(f"  Tabla cabecera ignorada y={dt.y} p.{page_num}")
                        continue
                    ts = self.table_detector.extract_text(
                        image, dt, self.ocr, cell_dir, min_conf=self.min_conf,
                    )
                    for f in cell_dir.glob("*.png"):
                        f.unlink(missing_ok=True)
                    ts = self._prune_empty_columns(ts)
                    tables_found.append((float(dt.y), ts))
                    table_bboxes.append((dt.x, dt.y, dt.w, dt.h))

                if tables_found:
                    log.info(f"  Página {page_num}: {len(tables_found)} tabla(s)")

            # ── 2. Regiones de texto ───────────────────────────────
            regions = self.text_region_detector.detect(
                image, page=page_num, table_bboxes=table_bboxes,
            )

            if save_images:
                debug_dir = out / "images"
                debug_dir.mkdir(parents=True, exist_ok=True)
                self.text_region_detector.save_debug_image(
                    image, regions, table_bboxes,
                    debug_dir / f"page_{page_num:03d}_text_regions.png",
                )
            log.info(f"  Página {page_num}: {len(regions)} región(es) de texto")

            # ── 3. OCR de texto ────────────────────────────────────
            if regions:
                # OCR región a región, de arriba a abajo
                for region in regions:
                    text = self._ocr_region_text(image, region, page_num, crop_dir)
                    if text:
                        global_stream.append((page_num, float(region.y), "text", text))
            else:
                # Fallback: OCR de página completa excluyendo tablas
                log.info(f"  Página {page_num}: sin regiones → OCR página completa")
                blocks = self.ocr.extract_blocks(img_path, min_conf=self.min_conf)
                for b in blocks:
                    cx = b["x"] + b["w"] / 2
                    cy = b["y"] + b["h"] / 2
                    in_table = any(
                        tx <= cx <= tx + tw and ty <= cy <= ty + th
                        for tx, ty, tw, th in table_bboxes
                    )
                    if not in_table and b["text"].strip():
                        global_stream.append(
                            (page_num, float(b["y"]), "text", b["text"].strip())
                        )

            # ── 4. Añadir tablas al stream ─────────────────────────
            for t_y, ts in tables_found:
                global_stream.append((page_num, t_y, "table", ts))

    # ------------------------------------------------------------------

    def _ocr_region_text(
        self,
        page_img: "Image.Image",
        region,
        page_num: int,
        tmp_dir: Path,
    ) -> str:
        """
        Recorta una región de texto y devuelve su contenido como string.
        Usa OCREngine.page_to_text() que ya respeta el orden de lectura interno.
        """
        PAD = 6
        img_w, img_h = page_img.size
        x1 = max(region.x - PAD, 0)
        y1 = max(region.y - PAD, 0)
        x2 = min(region.x + region.w + PAD, img_w)
        y2 = min(region.y + region.h + PAD, img_h)

        crop = page_img.crop((x1, y1, x2, y2))
        crop_path = tmp_dir / f"p{page_num}_r{region.region_id}.png"
        crop.save(str(crop_path))
        crop.close()

        text = self.ocr.page_to_text(str(crop_path), min_conf=self.min_conf)
        crop_path.unlink(missing_ok=True)

        return re.sub(r"\s+", " ", text).strip()

    # ------------------------------------------------------------------

    @staticmethod
    def _stream_to_document(
        stream: list[tuple[int, float, str, object]],
    ) -> DocumentStructure:
        """
        Convierte el stream ordenado (page, y, kind, payload) en DocumentStructure.
        Una sección única preserva el orden de lectura exacto.
        """
        main_section = Section(
            heading="__contenido__", level=0,
            blocks=[], tables=[], subsections=[],
        )

        for page, y, kind, payload in stream:
            if kind == "text":
                text = str(payload).strip()
                if text:
                    main_section.blocks.append(RawBlock(
                        type="paragraph",
                        text=text,
                        level=0,
                        page=page,
                        bbox=[],
                        confidence=0.0,
                        y=y,
                    ))
            elif kind == "table":
                main_section.tables.append(payload)

        sections = [main_section] if (main_section.blocks or main_section.tables) else []

        return DocumentStructure(
            title="",
            sections=sections,
            tables=[],
            raw_blocks=list(main_section.blocks),
        )

    # ------------------------------------------------------------------
    # Rama nativa (PDF vectorial)
    # ------------------------------------------------------------------

    def _run_native(
        self,
        pdf_path: str,
        pdf_name: str,
        out: Path,
        pages: Optional[list[int]],
    ) -> DocumentStructure:
        log.info("PDF vectorial — usando extracción nativa (pdfplumber)")

        all_blocks, native_tables = extract_native(pdf_path, pages=pages)

        if not all_blocks:
            log.warning("Extracción nativa sin resultados — reintentando con OCR")
            return self._run_ocr(pdf_path, pdf_name, out, pages, self.save_images)

        log.info(f"Tablas nativas válidas: {len(native_tables)}")

        avg_h = sum(b["h"] for b in all_blocks) / len(all_blocks) if all_blocks else 1.0
        classify_blocks(all_blocks, avg_h=avg_h)

        blocks_by_page: dict[int, list[dict]] = defaultdict(list)
        for b in all_blocks:
            blocks_by_page[b["page"]].append(b)
        for page_blocks in blocks_by_page.values():
            n_cols = detect_columns(page_blocks)
            if n_cols > 1:
                page_blocks[:] = reorder_for_columns(page_blocks, n_cols)
        all_blocks = [b for pn in sorted(blocks_by_page) for b in blocks_by_page[pn]]

        cleaned       = clean_blocks(all_blocks)
        doc_structure = build_document(cleaned, native_tables)
        full_text     = blocks_to_text(cleaned)

        (out / f"{pdf_name}_native.txt").write_text(full_text, encoding="utf-8")
        self.json_writer.write(doc_structure, out / f"{pdf_name}.json")
        self.md_renderer.write(doc_structure, out / f"{pdf_name}.md")
        self._print_summary(doc_structure)
        return doc_structure

    # ------------------------------------------------------------------
    # Utilidades
    # ------------------------------------------------------------------

    def _filter_pages(
        self, all_imgs: list[str], pages: Optional[list[int]]
    ) -> list[tuple[int, str]]:
        indexed = list(enumerate(all_imgs, 1))
        if pages:
            sel = set(pages)
            return [(i, p) for i, p in indexed if i in sel]
        return indexed

    def _print_summary(self, doc: DocumentStructure) -> None:
        def _count_tables(sections) -> int:
            total = 0
            for s in sections:
                total += len(s.tables)
                total += _count_tables(s.subsections)
            return total

        all_tables = len(doc.tables) + _count_tables(doc.sections)
        sep = "═" * 58
        print(f"\n{sep}")
        print("  📋  RESUMEN DE EXTRACCIÓN")
        print(sep)
        print(f"  Título           : {doc.title or 'N/D'}")
        print(f"  Secciones        : {len(doc.sections)}")
        print(f"  Tablas           : {all_tables}")
        print(f"{sep}\n")

    @staticmethod
    def _prune_empty_columns(ts: TableStructure) -> TableStructure:
        """Elimina columnas donde el header y todos los valores están vacíos."""
        headers = ts.headers
        if not headers:
            return ts
        keep = []
        for h in headers:
            col_has_content = bool(str(h).strip())
            if not col_has_content:
                for row in ts.rows:
                    if str(row.get(h, "")).strip():
                        col_has_content = True
                        break
            if col_has_content:
                keep.append(h)
        if len(keep) == len(headers):
            return ts
        new_rows = [{h: row.get(h, "") for h in keep} for row in ts.rows]
        return TableStructure(
            headers=keep,
            rows=new_rows,
            page=ts.page,
            caption=ts.caption,
            y=ts.y,
        )