"""
Métricas de calidad para el pipeline de extracción estructural.

Todas las funciones son puras y sin estado: reciben ground truth e hipótesis
y devuelven un escalar. No dependen del pipeline, así que pueden usarse tanto
desde el harness como desde un notebook de análisis.

Métricas implementadas:
  - cer / wer                    fidelidad de texto (Levenshtein sobre NFC)
  - grits_top / grits_con        estructura y contenido de tablas
  - teds / teds_struct           similitud de árbol HTML (requiere `apted`)
  - reading_order_distance       orden de lectura

Nota sobre GriTS: la métrica original (Smock et al., ICDAR 2023) se define
sobre la subestructura común máxima 2D, cuyo cálculo exacto es NP-difícil.
Igual que la implementación de referencia (factored 2D-MSS), aquí se busca
UNA alineación de filas y UNA de columnas para toda la rejilla, cada una por
programación dinámica, y se puntúa el producto de ambas.
"""

from __future__ import annotations

import unicodedata
from typing import Callable, Sequence

try:
    from rapidfuzz.distance import Levenshtein as _rf_levenshtein
except ImportError:  # pragma: no cover
    _rf_levenshtein = None

# ─────────────────────────────────────────────────────────────────────────────
#  Distancia de edición
# ─────────────────────────────────────────────────────────────────────────────


def _levenshtein(ref: Sequence, hyp: Sequence) -> int:
    """
    Distancia de edición entre dos secuencias de elementos hashables.

    Usa `rapidfuzz` si está instalado; el fallback en Python puro es
    O(len(ref) × len(hyp)) y tarda segundos en una página completa.
    """
    if _rf_levenshtein is not None:
        return _rf_levenshtein.distance(ref, hyp)

    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)

    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i]
        for j, h in enumerate(hyp, start=1):
            cur.append(min(
                prev[j] + 1,                       # borrado
                cur[j - 1] + 1,                    # inserción
                prev[j - 1] + (0 if r == h else 1)  # sustitución
            ))
        prev = cur
    return prev[-1]


def _normalize(text: str) -> str:
    """Normaliza a Unicode NFC y colapsa espacios — comparar tildes compuestas
    contra descompuestas produce un CER falso."""
    return " ".join(unicodedata.normalize("NFC", text).split())


# ─────────────────────────────────────────────────────────────────────────────
#  Fidelidad de texto
# ─────────────────────────────────────────────────────────────────────────────


def cer(reference: str, hypothesis: str) -> float:
    """
    Character Error Rate: distancia de edición a nivel carácter, normalizada
    por la longitud de la referencia. 0.0 es perfecto.

    Un CER > 1.0 es posible si la hipótesis inventa mucho más texto del que hay.
    """
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate: igual que cer() pero sobre tokens separados por espacio."""
    ref = _normalize(reference).split()
    hyp = _normalize(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(ref, hyp) / len(ref)


# ─────────────────────────────────────────────────────────────────────────────
#  Orden de lectura
# ─────────────────────────────────────────────────────────────────────────────


def reading_order_distance(
    reference: Sequence[str],
    hypothesis: Sequence[str],
) -> float:
    """
    Reading Order Edit Distance normalizada.

    Recibe dos secuencias de identificadores de bloque (los mismos bloques en
    distinto orden) y mide cuánto se desvía el orden extraído del canónico.

    Es la métrica que delata el entrelazado de columnas: dos columnas leídas
    en zigzag conservan todos los bloques pero destrozan la secuencia.
    """
    if not reference:
        return 0.0
    return _levenshtein(list(reference), list(hypothesis)) / len(reference)


# ─────────────────────────────────────────────────────────────────────────────
#  Estructura de tablas — GriTS
# ─────────────────────────────────────────────────────────────────────────────


def _string_similarity(a: str, b: str) -> float:
    """Similitud [0,1] entre dos textos de celda, basada en distancia de edición."""
    a, b = _normalize(a), _normalize(b)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return max(0.0, 1.0 - _levenshtein(a, b) / longest)


def _align_1d(
    n: int,
    m: int,
    score: Callable[[int, int], float],
) -> tuple[float, list[tuple[int, int]]]:
    """
    Mejor alineación monótona entre dos secuencias de longitudes n y m
    (LCS ponderado). Devuelve la suma de puntuaciones y los pares (i, j)
    emparejados.
    """
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = max(
                dp[i - 1][j],
                dp[i][j - 1],
                dp[i - 1][j - 1] + score(i - 1, j - 1),
            )

    pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if dp[i][j] == dp[i - 1][j]:
            i -= 1
        elif dp[i][j] == dp[i][j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
    pairs.reverse()
    return dp[n][m], pairs


def _align_outer(
    n_outer: int,
    m_outer: int,
    n_inner: int,
    m_inner: int,
    reward: Callable[[int, int, int, int], float],
) -> list[tuple[int, int]]:
    """
    Alinea la dimensión exterior (filas o columnas). El coste de emparejar dos
    líneas exteriores es la mejor alineación 1D de sus celdas.
    """
    def line_score(i: int, j: int) -> float:
        return _align_1d(n_inner, m_inner, lambda k, l: reward(i, j, k, l))[0]

    return _align_1d(n_outer, m_outer, line_score)[1]


def _check_rectangular(grid: Sequence[Sequence], name: str) -> None:
    widths = {len(row) for row in grid}
    if len(widths) > 1:
        raise ValueError(
            f"{name}: la rejilla debe ser rectangular (anchos de fila {sorted(widths)}); "
            "repite las celdas combinadas en cada posición que cubren"
        )


def _grits(
    ref_grid: Sequence[Sequence],
    hyp_grid: Sequence[Sequence],
    similarity: Callable[[object, object], float],
) -> float:
    """
    Aproximación factorizada de GriTS (factored 2D-MSS).

    Obtiene una alineación de filas y otra de columnas, cada una puntuando los
    pares de líneas con su mejor alineación interna, y suma la similitud de
    las celdas en la intersección de ambas. Devuelve el F-score:
    2·coincidencia / (celdas_ref + celdas_hyp).
    """
    _check_rectangular(ref_grid, "ref_grid")
    _check_rectangular(hyp_grid, "hyp_grid")

    ref_rows, hyp_rows = len(ref_grid), len(hyp_grid)
    ref_cols = len(ref_grid[0]) if ref_rows else 0
    hyp_cols = len(hyp_grid[0]) if hyp_rows else 0
    n_ref, n_hyp = ref_rows * ref_cols, hyp_rows * hyp_cols
    if n_ref == 0 and n_hyp == 0:
        return 1.0
    if n_ref == 0 or n_hyp == 0:
        return 0.0

    # rewards[i][j][k][l] = sim(ref[i][k], hyp[j][l]); se reutiliza en ambas pasadas.
    rewards = [
        [
            [[similarity(ref_grid[i][k], hyp_grid[j][l]) for l in range(hyp_cols)]
             for k in range(ref_cols)]
            for j in range(hyp_rows)
        ]
        for i in range(ref_rows)
    ]

    row_pairs = _align_outer(
        ref_rows, hyp_rows, ref_cols, hyp_cols,
        lambda i, j, k, l: rewards[i][j][k][l],
    )
    col_pairs = _align_outer(
        ref_cols, hyp_cols, ref_rows, hyp_rows,
        lambda k, l, i, j: rewards[i][j][k][l],
    )

    matched = sum(
        rewards[i][j][k][l]
        for i, j in row_pairs
        for k, l in col_pairs
    )
    return 2 * matched / (n_ref + n_hyp)


def grits_con(
    ref_grid: Sequence[Sequence[str]],
    hyp_grid: Sequence[Sequence[str]],
) -> float:
    """
    GriTS-Con: similitud de CONTENIDO. Las celdas son cadenas de texto.

    Mide si el texto acabó en la celda correcta, que es exactamente lo que un
    aplanamiento de tabla destruye. Las rejillas deben ser rectangulares: una
    celda combinada repite su texto en cada posición que cubre.
    """
    return _grits(ref_grid, hyp_grid, _string_similarity)


def grits_top(
    ref_grid: Sequence[Sequence[tuple[int, int]]],
    hyp_grid: Sequence[Sequence[tuple[int, int]]],
) -> float:
    """
    GriTS-Top: similitud de TOPOLOGÍA. Las celdas son tuplas (rowspan, colspan).

    Ignora por completo el texto: evalúa si la rejilla reconstruida tiene la
    misma forma que la real, incluyendo celdas combinadas. Las rejillas deben
    ser rectangulares: una celda combinada repite su tupla en cada posición
    que cubre.
    """
    return _grits(ref_grid, hyp_grid, lambda a, b: 1.0 if tuple(a) == tuple(b) else 0.0)


# ─────────────────────────────────────────────────────────────────────────────
#  Estructura de tablas — TEDS
# ─────────────────────────────────────────────────────────────────────────────


class _TableNode:
    """Nodo del árbol HTML con los atributos que compara TEDS."""

    __slots__ = ("tag", "colspan", "rowspan", "text", "children")

    def __init__(self, tag: str, colspan: int, rowspan: int, text: str, children: list):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.text = text
        self.children = children


def _span(element, attr: str) -> int:
    try:
        return int(element.get(attr, 1))
    except ValueError:
        return 1


def _to_table_tree(element) -> tuple[_TableNode, int]:
    """Convierte un elemento lxml en _TableNode. Devuelve (árbol, nº de nodos)."""
    is_cell = element.tag in ("td", "th")
    children: list[_TableNode] = []
    size = 1
    # Los comentarios y processing instructions tienen tag no-str: se ignoran.
    for child in element:
        if isinstance(child.tag, str):
            node, n = _to_table_tree(child)
            children.append(node)
            size += n
    text = _normalize("".join(element.itertext())) if is_cell else ""
    return _TableNode(element.tag, _span(element, "colspan"), _span(element, "rowspan"), text, children), size


def teds(ref_html: str, hyp_html: str, structure_only: bool = False) -> float:
    """
    Tree Edit Distance Similarity entre dos tablas en HTML (Zhong et al., 2020).

    Como en la implementación de PubTabNet, renombrar un nodo cuesta 1 si
    difieren la etiqueta, colspan o rowspan; entre dos celdas estructuralmente
    iguales cuesta la distancia de edición normalizada entre sus textos.

    Requiere `apted` y `lxml` instalados; si faltan, lanza ImportError con la
    instrucción de instalación en lugar de fallar de forma opaca.

    Args:
        structure_only: si True calcula TEDS-Struct, ignorando el texto de las
                        celdas y evaluando solo etiquetas y spans.
    """
    try:
        from apted import APTED, Config          # type: ignore
        from lxml import html as lxml_html       # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TEDS requiere `apted` y `lxml`: pip install apted lxml"
        ) from exc

    class _Cfg(Config):
        valuecls = float

        def rename(self, a: _TableNode, b: _TableNode) -> float:
            if (a.tag, a.colspan, a.rowspan) != (b.tag, b.colspan, b.rowspan):
                return 1.0
            if structure_only or a.tag not in ("td", "th"):
                return 0.0
            return 1.0 - _string_similarity(a.text, b.text)

    ref_tree, n_ref = _to_table_tree(lxml_html.fromstring(ref_html))
    hyp_tree, n_hyp = _to_table_tree(lxml_html.fromstring(hyp_html))

    distance = APTED(ref_tree, hyp_tree, _Cfg()).compute_edit_distance()

    # Normalización estándar de TEDS: distancia / nº máximo de nodos.
    return max(0.0, 1.0 - distance / max(n_ref, n_hyp, 1))


def teds_struct(ref_html: str, hyp_html: str) -> float:
    """TEDS restringido a la estructura, ignorando el texto de las celdas."""
    return teds(ref_html, hyp_html, structure_only=True)
