"""Метрики качества дедупликации на уровне пар записей.

Сравнивается предсказанное разбиение на кластеры (``cluster_id``) с эталонным
(``gold_cluster``). Для каждой неупорядоченной пары записей определяется, верно
ли модель отнесла их к одной сущности.
"""

from __future__ import annotations

from itertools import combinations

from refnorm.core.models import DedupMetrics, Record


def pair_metrics(records: list[Record]) -> DedupMetrics:
    """Посчитать TP/FP/FN/TN и производные метрики по всем парам записей.

    Учитываются только записи с известным эталонным кластером (``gold_cluster``
    задан). Положительная пара — обе записи относятся к одной сущности.
    """
    labeled = [r for r in records if r.gold_cluster is not None]
    metrics = DedupMetrics()

    for a in range(len(labeled)):
        for b in range(a + 1, len(labeled)):
            ra, rb = labeled[a], labeled[b]
            predicted_same = (
                ra.cluster_id is not None and ra.cluster_id == rb.cluster_id
            )
            gold_same = ra.gold_cluster == rb.gold_cluster
            if predicted_same and gold_same:
                metrics.tp += 1
            elif predicted_same and not gold_same:
                metrics.fp += 1
            elif not predicted_same and gold_same:
                metrics.fn += 1
            else:
                metrics.tn += 1
    return metrics


def blocking_recall(
    records: list[Record], candidate_pairs: list[tuple[int, int]]
) -> float:
    """Доля эталонных пар-дубликатов, попавших в кандидаты блокировки.

    Метрика «потолка» дедупликации: пара, не попавшая в кандидаты, не сможет
    быть распознана классификатором ни при каком пороге. Считается как
    отношение числа gold-пар, присутствующих среди кандидатов, к общему числу
    gold-пар (по позициям записей в списке).
    """
    by_cluster: dict[int, list[int]] = {}
    for pos, record in enumerate(records):
        if record.gold_cluster is not None:
            by_cluster.setdefault(record.gold_cluster, []).append(pos)

    gold_pairs = set()
    for positions in by_cluster.values():
        for a, b in combinations(positions, 2):
            gold_pairs.add((a, b) if a < b else (b, a))
    if not gold_pairs:
        return 1.0

    candidates = {(i, j) if i < j else (j, i) for i, j in candidate_pairs}
    captured = len(gold_pairs & candidates)
    return captured / len(gold_pairs)
