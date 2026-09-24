"""
Harness de evaluación: métricas objetivas sobre un golden dataset anotado.

Sin esto ningún cambio del pipeline es medible. Todas las fases posteriores
se comparan contra la línea base que produce este paquete.
"""

from evaluation.metrics import (
    cer,
    wer,
    grits_con,
    grits_top,
    reading_order_distance,
    teds,
    teds_struct,
)

__all__ = [
    "cer",
    "wer",
    "grits_con",
    "grits_top",
    "reading_order_distance",
    "teds",
    "teds_struct",
]
