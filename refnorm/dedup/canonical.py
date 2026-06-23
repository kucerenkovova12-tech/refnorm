"""Выбор канонической (эталонной) записи в каждом кластере дубликатов.

Канонической назначается «медоида» кластера — запись, наиболее похожая на все
остальные (максимум суммарного сходства). Для одиночных кластеров канонической
является сама запись.
"""

from __future__ import annotations

from rapidfuzz import fuzz

from refnorm.core.models import Cluster, Record


def assign_canonical(
    clusters: list[Cluster], records: list[Record]
) -> list[Cluster]:
    """Проставить кластерам канонический идентификатор и значение."""
    by_id = {r.id: r for r in records}

    for cluster in clusters:
        members = [by_id[mid] for mid in cluster.member_ids]
        if len(members) == 1:
            best = members[0]
        else:
            best = _medoid(members)
        cluster.canonical_id = best.id
        cluster.canonical_value = best.value
    return clusters


# Латинские символы-омоглифы — признак «грязного» (спутанного) значения.
_LATIN_HOMOGLYPHS = set("aeopcyxkmth")


def _penalty(value: str) -> int:
    """Штраф за «загрязнённость» значения (чем меньше, тем чище запись)."""
    penalty = 0
    if value.isupper():
        penalty += 2                                   # ВЕСЬ ВЕРХНИЙ РЕГИСТР
    if "  " in value:
        penalty += 1                                   # двойные пробелы
    if value.strip().endswith("."):
        penalty += 1                                   # точка в конце
    if value[:1] in {'"', "'"} or value[-1:] in {'"', "'"}:
        penalty += 1                                   # обрамляющие кавычки
    penalty += sum(ch in _LATIN_HOMOGLYPHS for ch in value.lower())  # омоглифы
    return penalty


def _medoid(members: list[Record]) -> Record:
    """Выбрать каноническую запись: самую «чистую» и представительную.

    Сначала учитывается чистота значения (минимальный штраф), затем — близость
    к остальным записям кластера (медоида), затем — длина значения. Так
    канонической становится наименее искажённая форма наименования.
    """
    def sim(candidate: Record) -> float:
        return sum(
            fuzz.token_set_ratio(candidate.normalized, other.normalized)
            for other in members
            if other is not candidate
        )

    # Минимизируем штраф, затем максимизируем сходство и длину.
    return min(
        members,
        key=lambda r: (_penalty(r.value), -sim(r), -len(r.value)),
    )
