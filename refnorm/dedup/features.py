"""Признаки сходства пары строк для модели классификации дубликатов.

Каждая пара нормализованных значений описывается вектором метрик сходства из
библиотеки RapidFuzz, дополненным простыми структурными признаками. На этих
векторах обучается классификатор (см. ``model.py``).
"""

from __future__ import annotations

from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler

# Порядок имён строго соответствует порядку значений в pair_features().
FEATURE_NAMES = [
    "ratio",
    "partial_ratio",
    "token_sort_ratio",
    "token_set_ratio",
    "jaro_winkler",
    "len_ratio",
    "token_jaccard",
]


def _token_jaccard(a: str, b: str) -> float:
    """Жаккардово сходство множеств токенов (0..100)."""
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 100.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return 100.0 * inter / union


def _len_ratio(a: str, b: str) -> float:
    """Отношение длин (короткая/длинная) в процентах."""
    la, lb = len(a), len(b)
    if la == 0 and lb == 0:
        return 100.0
    if la == 0 or lb == 0:
        return 0.0
    return 100.0 * min(la, lb) / max(la, lb)


def pair_features(a: str, b: str) -> list[float]:
    """Вектор признаков сходства пары нормализованных строк (значения 0..100)."""
    return [
        fuzz.ratio(a, b),
        fuzz.partial_ratio(a, b),
        fuzz.token_sort_ratio(a, b),
        fuzz.token_set_ratio(a, b),
        JaroWinkler.normalized_similarity(a, b) * 100.0,
        _len_ratio(a, b),
        _token_jaccard(a, b),
    ]
