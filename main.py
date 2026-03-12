"""
CLI del pipeline OCR para documentos estructurados.

Uso:
    python main.py documento.pdf
    python main.py documento.pdf -o resultados/ --dpi 400 --tensorrt
    python main.py documento.pdf --pages 1 2 3 4 5 --no-gpu
"""

import warnings
warnings.filterwarnings("ignore", message="urllib3.*doesn't match a supported version")
warnings.filterwarnings("ignore", category=UserWarning, module="paddle")

import argparse
import logging


def _setup_logging(verbose: bool) -> None:
    """
    Configura el root logger explícitamente.

    No usamos basicConfig() porque los imports de paddleocr/paddle ejecutan
    código a nivel de módulo que puede añadir handlers o tocar el sistema de
    logging antes de que basicConfig() se llame, haciendo que este no tenga
    efecto (basicConfig es no-op si el root logger ya tiene handlers).

    Esta función limpia cualquier handler previo y reconstruye la configuración
    desde cero, garantizando que todos los logs de INFO en adelante sean visibles
    independientemente del orden de imports.
    """
    root = logging.getLogger()
    # Limpiar handlers que pudieron añadirse durante imports previos
    root.handlers.clear()
    root.setLevel(logging.DEBUG if verbose else logging.INFO)

    handler = logging.StreamHandler()
    handler.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s  %(levelname)-7s  %(message)s",
        datefmt="%H:%M:%S",
    ))
    root.addHandler(handler)

    # Silenciar librerías externas ruidosas independientemente del nivel global
    for _noisy in ("paddleocr", "paddlex", "ppocr", "paddle", "ppcls", "ppdet",
                   "urllib3", "PIL", "pdf2image"):
        logging.getLogger(_noisy).setLevel(logging.ERROR)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="doc_ocr",
        description="OCR pipeline para extracción estructural de documentos PDF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("pdf",
        help="Ruta al archivo PDF de entrada")
    p.add_argument("-o", "--output", default="output",
        help="Directorio de salida")
    p.add_argument("--dpi", type=int, default=300,
        help="Resolución DPI para conversión PDF → imagen")
    p.add_argument("--no-gpu", action="store_true",
        help="Forzar ejecución en CPU")
    p.add_argument("--tensorrt", action="store_true",
        help="Activar TensorRT (requiere instalación previa)")
    p.add_argument("--min-conf", type=float, default=0.45,
        help="Confianza mínima OCR para incluir un bloque [0.0 - 1.0]")
    p.add_argument("--pages", type=int, nargs="+", metavar="N",
        help="Páginas a procesar en base 1 (ej: --pages 1 2 3)")
    p.add_argument("-v", "--verbose", action="store_true",
        help="Mostrar logs de depuración")
    p.add_argument("--save-images", action="store_true",
        help="Guardar imágenes PNG en el directorio de salida")
    p.add_argument("--mode", choices=["auto", "native", "ocr"], default="auto",
        help="Modo de extracción: auto=detectar automáticamente, "
             "native=forzar pdfplumber, ocr=forzar OCR")
    return p


def main() -> None:
    args = build_parser().parse_args()

    # Configurar logging ANTES de importar el pipeline — los imports de paddle
    # y paddleocr ejecutan código a nivel de módulo que interfiere con basicConfig.
    _setup_logging(args.verbose)

    # Import tardío intencional: el pipeline arrastra paddleocr, paddle, cv2, etc.
    # Importarlos aquí garantiza que _setup_logging() ya limpió el estado del
    # sistema de logging antes de que esas librerías lo toquen.
    from pipeline import ResolutionPipeline

    pipeline = ResolutionPipeline(
        dpi=args.dpi,
        use_gpu=not args.no_gpu,
        use_tensorrt=args.tensorrt,
        min_confidence=args.min_conf,
    )
    pipeline.run(
        args.pdf,
        output_dir=args.output,
        pages=args.pages,
        save_images=args.save_images,
        mode=args.mode,
    )


if __name__ == "__main__":
    main()