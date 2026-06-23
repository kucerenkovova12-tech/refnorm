"""Модель машинного обучения для классификации пар «дубликат / не дубликат».

Используется логистическая регрессия со стандартизацией признаков
(scikit-learn Pipeline). Модель обучается на векторах признаков сходства
(см. ``features.py``) с метками, полученными из эталонной разметки кластеров.
Обученная модель сохраняется/загружается через joblib.
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from refnorm.core.models import Record
from refnorm.dedup.blocking import candidate_pairs
from refnorm.dedup.features import pair_features


class DuplicateClassifier:
    """Классификатор пар записей на дубликаты.

    Обёртка над sklearn-конвейером: масштабирование признаков + логистическая
    регрессия. Предоставляет обучение, предсказание вероятностей, а также
    сборку обучающей выборки из размеченных записей.
    """

    def __init__(self, random_seed: int = 42) -> None:
        self._pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_seed)),
        ])
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, x: np.ndarray, y: np.ndarray) -> DuplicateClassifier:
        """Обучить модель на матрице признаков X и метках y."""
        self._pipeline.fit(x, y)
        self._fitted = True
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Вероятности класса «дубликат» для каждой пары."""
        if not self._fitted:
            raise RuntimeError("Модель не обучена")
        return self._pipeline.predict_proba(x)[:, 1]

    def coefficients(self) -> dict[str, float]:
        """Веса признаков обученной логистической регрессии (для интерпретации)."""
        from refnorm.dedup.features import FEATURE_NAMES
        clf: LogisticRegression = self._pipeline.named_steps["clf"]
        return dict(zip(FEATURE_NAMES, clf.coef_[0].tolist(), strict=True))

    @staticmethod
    def build_training_data(
        records: list[Record],
        block_prefix: int,
        min_similarity: float,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
        """Сформировать обучающую выборку из размеченных записей.

        Положительные примеры — все пары записей внутри одного эталонного
        кластера. Отрицательные — «трудные» пары из блокировки, относящиеся к
        разным кластерам, дополненные случайными «лёгкими» парами разных
        кластеров для баланса классов. Возвращает (X, y, pairs).
        """
        rnd = random.Random(seed)  # nosec B311 — сэмплинг негативов, не криптография
        by_cluster: dict[int, list[int]] = defaultdict(list)
        for idx, record in enumerate(records):
            if record.gold_cluster is not None:
                by_cluster[record.gold_cluster].append(idx)

        positives: list[tuple[int, int]] = []
        for indices in by_cluster.values():
            for a in range(len(indices)):
                for b in range(a + 1, len(indices)):
                    positives.append((indices[a], indices[b]))

        # «Трудные» негативы: кандидаты из блокировки с разными кластерами.
        candidates = candidate_pairs(records, block_prefix, min_similarity)
        negatives = [
            (i, j) for i, j in candidates
            if records[i].gold_cluster != records[j].gold_cluster
        ]

        # «Лёгкие» негативы: случайные пары разных кластеров до баланса классов.
        all_idx = [i for idxs in by_cluster.values() for i in idxs]
        target = max(len(positives), 1)
        attempts = 0
        while len(negatives) < target and attempts < target * 20 and len(all_idx) > 1:
            i, j = rnd.sample(all_idx, 2)
            if records[i].gold_cluster != records[j].gold_cluster:
                negatives.append((i, j) if i < j else (j, i))
            attempts += 1

        pairs = positives + negatives
        labels = [1] * len(positives) + [0] * len(negatives)
        x_rows = [
            pair_features(records[i].normalized, records[j].normalized)
            for i, j in pairs
        ]
        return (
            np.array(x_rows, dtype=float),
            np.array(labels, dtype=int),
            pairs,
        )

    def save(self, path: str | Path) -> None:
        """Сохранить обученную модель на диск."""
        joblib.dump(self._pipeline, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> DuplicateClassifier:
        """Загрузить ранее сохранённую модель."""
        obj = cls()
        obj._pipeline = joblib.load(Path(path))
        obj._fitted = True
        return obj
