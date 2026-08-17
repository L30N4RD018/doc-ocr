"""
Renderizador Markdown desde DocumentStructure.

Produce un Markdown plano con tablas GFM intercaladas en su posición exacta.
Bloques de texto consecutivos cercanos se fusionan en párrafos.
"""

from __future__ import annotations
import re
import logging
from dataclasses import asdict
from pathlib import Path
from models.schemas import DocumentStructure, Section, CellData

log = logging.getLogger(__name__)

_ESC             = str.maketrans({"<": "&lt;", ">": "&gt;", "|": "\\|"})
_PAGE_BREAK_RE   = re.compile(r"[ \t]*\[PÁGINA\s+\d+\][ \t]*")
_MULTI_BLANK_RE  = re.compile(r"\n{3,}")
_NEWLINE_RE      = re.compile(r"\s*\n\s*")
_MULTI_SPACE_RE  = re.compile(r" {2,}")


def _clean_text(text: str) -> str:
    text = _PAGE_BREAK_RE.sub(" ", text)
    text = _NEWLINE_RE.sub(" ", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def _e(s: object) -> str:
    return str(s).translate(_ESC)


def _dedup_blanks(text: str) -> str:
    return _MULTI_BLANK_RE.sub("\n\n", text)


def _to_dict(obj) -> dict:
    return asdict(obj) if not isinstance(obj, dict) else obj


class MarkdownRenderer:
    """Renderiza un DocumentStructure como Markdown con tablas GFM."""

    def render(self, doc: DocumentStructure) -> str:
        parts: list[str] = []
        if doc.title:
            parts += [f"# {doc.title}", ""]

        for sec in doc.sections:
            self._render_section(parts, sec)

        if doc.tables:
            parts += ["## Tablas sin asignar", ""]
            for i, t in enumerate(doc.tables, 1):
                td = _to_dict(t)
                parts += [f"### Tabla {i} (página {td.get('page', '?')})", ""]
                self._render_table(parts, td)

        parts += ["---", "", r"_Generado automáticamente por doc\_ocr._"]
        return _dedup_blanks("\n".join(parts))

    def write(self, doc: DocumentStructure, path: str | Path) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(self.render(doc), encoding="utf-8")
        log.info(f"Markdown guardado → {dest}")
        return dest

    # ── privados ──────────────────────────────────────────────────────────

    def _render_section(self, p: list, sec: Section, depth: int = 0) -> None:
        sd = _to_dict(sec)
        label = sd.get("heading", "")
        if label and not label.startswith("__"):
            heading_prefix = "#" * min(sd.get("level", 1) + 1, 6) or "##"
            p += [f"{heading_prefix} {label}", ""]

        blocks = sd.get("blocks", [])
        tables = sd.get("tables", [])

        stream: list[tuple[int, float, str, dict]] = []
        for b in blocks:
            bd = _to_dict(b)
            stream.append((bd.get("page", 0), float(bd.get("y", 0)), "block", bd))
        for t in tables:
            td = _to_dict(t)
            stream.append((td.get("page", 0), float(td.get("y", 0)), "table", td))

        stream.sort(key=lambda x: (x[0], x[1]))

        avg_h = self._estimate_avg_h(blocks)
        max_fusion_gap = avg_h * 2.5

        fused_stream = self._fuse_paragraphs(stream, max_fusion_gap)

        for _, _, kind, item in fused_stream:
            if kind == "block":
                text = _clean_text(item.get("text", ""))
                if not text:
                    continue
                p.append(text)
                p.append("")

            elif kind == "table":
                self._render_table(p, item)

        for subsec in sd.get("subsections", []):
            self._render_section(p, subsec, depth + 1)

    def _fuse_paragraphs(
        self,
        stream: list[tuple],
        max_gap: float,
    ) -> list[tuple]:
        """
        Une bloques paragraph consecutivos de la misma página cuando:
          - No hay ningún elemento 'table' entre ellos.
          - El gap_y entre bloques es < max_gap.
        """
        if not stream:
            return stream

        result: list[tuple] = []
        i = 0
        while i < len(stream):
            page_i, y_i, kind_i, item_i = stream[i]

            if kind_i != "block":
                result.append(stream[i])
                i += 1
                continue

            texts = [_clean_text(item_i.get("text", ""))]
            y_ref = y_i
            j = i + 1

            while j < len(stream):
                page_j, y_j, kind_j, item_j = stream[j]

                if kind_j == "table":
                    break
                if page_j != page_i:
                    break
                if (y_j - y_ref) > max_gap:
                    break

                t = _clean_text(item_j.get("text", ""))
                if t:
                    texts.append(t)
                y_ref = y_j
                j += 1

            merged_text = " ".join(t for t in texts if t)
            merged_item = dict(item_i)
            merged_item["text"] = merged_text
            result.append((page_i, y_ref, kind_i, merged_item))
            i = j

        return result

    @staticmethod
    def _estimate_avg_h(blocks: list[dict]) -> float:
        """Altura media de bloque. Fallback 30px si no hay bloques con h."""
        heights = [_to_dict(b).get("h", 0) for b in blocks if _to_dict(b).get("h", 0) > 0]
        return sum(heights) / len(heights) if heights else 30.0

    def _render_table(self, p: list, td: dict) -> None:
        cells_grid = td.get("cells_grid", [])
        has_spans = any(
            isinstance(cell, (dict, CellData))
            and (
                (cell.get("rowspan", 1) if isinstance(cell, dict) else cell.rowspan) > 1
                or (cell.get("colspan", 1) if isinstance(cell, dict) else cell.colspan) > 1
            )
            for row in cells_grid
            for cell in row
        )

        if cells_grid and has_spans:
            self._render_html_table(p, cells_grid)
        else:
            self._render_gfm_table(p, td)

    def _render_gfm_table(self, p: list, td: dict) -> None:
        headers = td.get("headers", [])
        rows    = td.get("rows", [])
        if not headers and not rows:
            return
        if not headers and rows:
            headers = list(rows[0].keys())

        clean_headers = [_clean_text(str(h)) for h in headers]
        p.append("| " + " | ".join(_e(h) for h in clean_headers) + " |")
        p.append("|" + "---|" * len(clean_headers))

        for row in rows:
            cells = [_clean_text(str(row.get(h, ""))) for h in headers]
            p.append("| " + " | ".join(_e(c) for c in cells) + " |")

        p.append("")

    def _render_html_table(self, p: list, cells_grid: list) -> None:
        """Renderiza tabla con rowspan/colspan como HTML <table>.

        El grid ya llega con is_placeholder marcado en las posiciones correctas
        por _build_cells_grid — simplemente se omiten al emitir el HTML.
        La lógica de thead/tbody se basa en si ya se abrió tbody, no en r_idx fijo,
        para cubrir el caso de encabezados con rowspan > 1.
        """
        if not cells_grid:
            return

        def _cell(c) -> CellData:
            if isinstance(c, dict):
                return CellData(**{k: v for k, v in c.items() if k in ("text", "rowspan", "colspan", "is_placeholder")})
            return c

        n_rows = len(cells_grid)
        thead_open  = False
        tbody_open  = False

        p.append("<table>")

        for r_idx, row in enumerate(cells_grid):
            # Determinar si esta fila pertenece al thead o al tbody.
            # thead = fila 0 (siempre). El resto van al tbody.
            in_thead = (r_idx == 0)
            tag = "th" if in_thead else "td"

            if in_thead and not thead_open:
                p.append("<thead>")
                thead_open = True
            elif not in_thead and not tbody_open:
                if thead_open:
                    p.append("</thead>")
                p.append("<tbody>")
                tbody_open = True

            p.append("<tr>")
            for cell in row:
                cd = _cell(cell)
                if cd.is_placeholder:
                    continue
                attrs = ""
                if cd.rowspan > 1:
                    attrs += f' rowspan="{cd.rowspan}"'
                if cd.colspan > 1:
                    attrs += f' colspan="{cd.colspan}"'
                text = _clean_text(cd.text) if cd.text else ""
                p.append(f"  <{tag}{attrs}>{_e(text)}</{tag}>")
            p.append("</tr>")

        if tbody_open:
            p.append("</tbody>")
        elif thead_open:
            p.append("</thead>")

        p.append("</table>")
        p.append("")