"""Кластеризация дубликатов через систему непересекающихся множеств (DSU).

Предсказанные моделью пары-дубликаты задают рёбра графа; связные компоненты
этого графа образуют кластеры записей, относящихся к одной сущности.
"""

from __future__ import annotations

from refnorm.core.models import Cluster, Record


class _DSU:
    """Система непересекающихся множеств (union-find) со сжатием путей."""

    def __init__(self, n: int) -> None:
        self._parent = list(range(n))
        self._rank = [0] * n

    def find(self, x: int) -> int:
        while self._parent[x] != x:
            self._parent[x] = self._parent[self._parent[x]]
            x = self._parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self._rank[ra] < self._rank[rb]:
            ra, rb = rb, ra
        self._parent[rb] = ra
        if self._rank[ra] == self._rank[rb]:
            self._rank[ra] += 1


def build_clusters(
    records: list[Record], duplicate_pairs: list[tuple[int, int]]
) -> list[Cluster]:
    """Построить кластеры по записям и парам-дубликатам.

    Каждой записи проставляется ``cluster_id``. Возвращается список кластеров
    (включая одиночные записи, не имеющие дубликатов).
    """
    dsu = _DSU(len(records))
    for i, j in duplicate_pairs:
        dsu.union(i, j)

    # Группируем индексы записей по корню DSU.
    groups: dict[int, list[int]] = {}
    for idx in range(len(records)):
        root = dsu.find(idx)
        groups.setdefault(root, []).append(idx)

    clusters: list[Cluster] = []
    for cluster_id, (_, indices) in enumerate(sorted(groups.items())):
        member_ids = [records[i].id for i in indices]
        for i in indices:
            records[i].cluster_id = cluster_id
        clusters.append(Cluster(id=cluster_id, member_ids=member_ids))
    return clusters
