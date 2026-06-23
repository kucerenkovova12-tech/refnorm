"""Оркестратор конвейера нормализации справочника (фасад).

Связывает подсистемы: нормализацию текста, генерацию пар-кандидатов,
классификацию дубликатов моделью ML, кластеризацию, выбор канонической записи
и расчёт метрик (если есть эталонная разметка).
"""

from __future__ import annotations

import logging

import numpy as np

from refnorm.core.config import NormalizeConfig
from refnorm.core.models import NormalizationResult, Record
from refnorm.dedup.blocking import candidate_pairs
from refnorm.dedup.canonical import assign_canonical
from refnorm.dedup.cluster import build_clusters
from refnorm.dedup.features import pair_features
from refnorm.dedup.model import DuplicateClassifier
from refnorm.evaluation.metrics import pair_metrics
from refnorm.normalize.pipeline import Normalizer

logger = logging.getLogger("refnorm.service")


class NormalizationService:
    """Высокоуровневый фасад: записи на входе — результат нормализации на выходе."""

    def __init__(
        self, config: NormalizeConfig, classifier: DuplicateClassifier
    ) -> None:
        if not classifier.is_fitted:
            raise ValueError("Классификатор должен быть обучен")
        self._config = config
        self._classifier = classifier

    def run(self, records: list[Record]) -> NormalizationResult:
        """Выполнить полный цикл нормализации и дедупликации."""
        Normalizer(self._config).apply(records)
        logger.info("Нормализовано записей: %d", len(records))

        pairs = candidate_pairs(
            records, self._config.block_prefix, self._config.min_block_similarity
        )
        logger.info("Пар-кандидатов: %d", len(pairs))

        duplicate_pairs = self._predict_duplicates(records, pairs)
        logger.info("Пар-дубликатов: %d", len(duplicate_pairs))

        clusters = build_clusters(records, duplicate_pairs)
        assign_canonical(clusters, records)
        logger.info("Кластеров: %d", len(clusters))

        result = NormalizationResult(records=records, clusters=clusters)
        if any(r.gold_cluster is not None for r in records):
            result.metrics = pair_metrics(records)
        return result

    def _predict_duplicates(
        self, records: list[Record], pairs: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Оставить пары, которые модель относит к дубликатам по порогу."""
        if not pairs:
            return []
        features = np.array(
            [pair_features(records[i].normalized, records[j].normalized)
             for i, j in pairs],
            dtype=float,
        )
        probs = self._classifier.predict_proba(features)
        threshold = self._config.dup_threshold
        return [pair for pair, prob in zip(pairs, probs, strict=True)
                if prob >= threshold]
