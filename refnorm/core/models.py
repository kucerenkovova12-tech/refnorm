"""Модели данных предметной области.

Описывают запись справочника, кластер дубликатов, метрики качества
дедупликации и агрегированный результат нормализации.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Record:
    """Одна запись справочника.

    Attributes:
        id: уникальный идентификатор записи.
        value: исходное значение нормализуемого поля (например, наименование).
        fields: прочие поля записи (для отчёта/контекста).
        normalized: значение после нормализации текста (заполняется конвейером).
        cluster_id: идентификатор кластера дубликатов (после кластеризации).
        gold_cluster: эталонный кластер (если известен — для оценки качества).
    """

    id: int
    value: str
    fields: dict[str, Any] = field(default_factory=dict)
    normalized: str = ""
    cluster_id: int | None = None
    gold_cluster: int | None = None


@dataclass
class Cluster:
    """Кластер записей, признанных дубликатами одной сущности."""

    id: int
    member_ids: list[int] = field(default_factory=list)
    canonical_id: int | None = None
    canonical_value: str = ""

    @property
    def size(self) -> int:
        return len(self.member_ids)

    @property
    def is_duplicate_group(self) -> bool:
        """True, если кластер объединяет более одной записи (есть дубликаты)."""
        return self.size > 1


@dataclass
class DedupMetrics:
    """Метрики качества дедупликации на уровне пар записей.

    Пара считается «положительной», если обе записи относятся к одной сущности.
    Сравнивается предсказанное разбиение с эталонным (gold).
    """

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
        }


@dataclass
class NormalizationResult:
    """Итог работы конвейера нормализации справочника."""

    records: list[Record] = field(default_factory=list)
    clusters: list[Cluster] = field(default_factory=list)
    metrics: DedupMetrics | None = None

    @property
    def total_records(self) -> int:
        return len(self.records)

    @property
    def duplicate_clusters(self) -> list[Cluster]:
        """Кластеры, реально объединившие дубликаты (size > 1)."""
        return [c for c in self.clusters if c.is_duplicate_group]

    @property
    def duplicates_removed(self) -> int:
        """Сколько записей «схлопнулось» в канонические (records - clusters)."""
        return self.total_records - len(self.clusters)

    def stats(self) -> dict[str, Any]:
        """Сводная статистика для отчёта."""
        return {
            "total_records": self.total_records,
            "clusters": len(self.clusters),
            "duplicate_clusters": len(self.duplicate_clusters),
            "duplicates_removed": self.duplicates_removed,
            "reduction_pct": round(
                100 * self.duplicates_removed / self.total_records, 1
            ) if self.total_records else 0.0,
        }
