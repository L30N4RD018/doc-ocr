"""Serializa DocumentStructure a JSON."""

from __future__ import annotations
import json
import logging
from dataclasses import asdict
from pathlib import Path
from models.schemas import DocumentStructure

log = logging.getLogger(__name__)


class JSONWriter:

    def write(self, doc: DocumentStructure, path: str | Path) -> Path:
        """
        Vuelca un ``DocumentStructure`` a un archivo JSON con indentación legible.

        Args:
            doc:  Estructura del documento.
            path: Ruta de destino (se crea si no existe).

        Returns:
            Path al archivo generado.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(asdict(doc), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        log.info(f"JSON guardado → {dest}")
        return dest