"""Блокировка: генерация пар-кандидатов для сравнения.

Полный перебор пар имеет сложность O(n²) и неприемлем на больших справочниках.
Блокировка группирует записи по дешёвому ключу (префикс отсортированных
токенов) и порождает пары только внутри блоков, дополнительно отсекая
заведомо непохожие пары быстрым сходством RapidFuzz.
"""

from __future__ import annotations

from collections import defaultdict

from rapidfuzz import fuzz

from refnorm.core.models import Record
from refnorm.normalize.text import blocking_key

# Слишком общие токены (организационно-правовые формы, предлоги): не используем
# их как одиночные ключи блокировки, иначе блоки разрастаются и теряют смысл.
_STOPWORDS = frozenset({
    "общество", "с", "ограниченной", "ответственностью", "акционерное",
    "открытое", "закрытое", "публичное", "унитарное", "предприятие",
    "государственное", "муниципальное", "индивидуальный", "предприниматель",
    "и", "в", "на", "по", "для",
})
_MIN_TOKEN_LEN = 4


def _block_keys(normalized: str, prefix: int) -> set[str]:
    """Набор ключей блокировки для записи (мульти-проход).

    Помимо ключа из префикса отсортированных токенов (устойчив к перестановке
    слов) добавляются ключи-префиксы отдельных значимых токенов. Так запись
    попадает в один блок с дубликатом, даже если первое слово искажено, —
    достаточно совпадения по любому другому информативному токену.
    """
    keys = {blocking_key(normalized, prefix)}
    for token in normalized.split():
        if len(token) >= _MIN_TOKEN_LEN and token not in _STOPWORDS:
            keys.add(f"t:{token[:prefix]}")
    return keys


def candidate_pairs(
    records: list[Record], block_prefix: int, min_similarity: float
) -> list[tuple[int, int]]:
    """Сформировать пары индексов записей-кандидатов на сравнение.

    Args:
        records: записи с заполненным полем ``normalized``.
        block_prefix: длина префикса ключа блокировки.
        min_similarity: минимальное быстрое сходство (token_set_ratio, %).

    Returns:
        Список пар (i, j), i < j, без повторов.
    """
    blocks: dict[str, list[int]] = defaultdict(list)
    for idx, record in enumerate(records):
        for key in _block_keys(record.normalized, block_prefix):
            blocks[key].append(idx)

    pairs: set[tuple[int, int]] = set()
    for indices in blocks.values():
        for pos_a in range(len(indices)):
            for pos_b in range(pos_a + 1, len(indices)):
                i, j = indices[pos_a], indices[pos_b]
                key = (i, j) if i < j else (j, i)
                if key in pairs:
                    continue
                # Быстрый предфильтр: отбрасываем явно непохожие пары.
                quick = fuzz.token_set_ratio(
                    records[i].normalized, records[j].normalized
                )
                if quick >= min_similarity:
                    pairs.add(key)

    return sorted(pairs)
