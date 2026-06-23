"""Сквозные тесты сервиса нормализации."""

from __future__ import annotations

import random

import pytest

from refnorm.core.config import NormalizeConfig
from refnorm.core.models import Record
from refnorm.datagen import SyntheticConfig, generate_dataset
from refnorm.dedup.model import DuplicateClassifier
from refnorm.normalize.pipeline import Normalizer
from refnorm.service import NormalizationService


def _train_test_split(records, seed=7, frac=0.6):
    rnd = random.Random(seed)
    gold = sorted({r.gold_cluster for r in records})
    rnd.shuffle(gold)
    train_ids = set(gold[: int(len(gold) * frac)])
    train = [r for r in records if r.gold_cluster in train_ids]
    test = [r for r in records if r.gold_cluster not in train_ids]
    return train, test


def _fit(train, config):
    Normalizer(config).apply(train)
    x, y, _ = DuplicateClassifier.build_training_data(
        train, config.block_prefix, config.min_block_similarity
    )
    return DuplicateClassifier(config.random_seed).fit(x, y)


def test_service_requires_fitted_classifier(config):
    with pytest.raises(ValueError):
        NormalizationService(config, DuplicateClassifier())


def test_end_to_end_quality_on_holdout():
    # Усредняем по нескольким зёрнам: одиночный прогон на малом тесте нестабилен.
    f1s, precisions = [], []
    for seed in range(6):
        config = NormalizeConfig(random_seed=seed)
        records = generate_dataset(SyntheticConfig(seed=seed))
        train, test = _train_test_split(records, seed=seed)
        clf = _fit(train, config)
        result = NormalizationService(config, clf).run(test)
        assert result.metrics is not None
        f1s.append(result.metrics.f1)
        precisions.append(result.metrics.precision)

    mean_f1 = sum(f1s) / len(f1s)
    mean_precision = sum(precisions) / len(precisions)
    # Реалистичные пороги для синтетики с «трудными» негативами (не идеал).
    assert mean_f1 >= 0.8, f"mean F1={mean_f1:.3f}"
    assert mean_precision >= 0.8, f"mean precision={mean_precision:.3f}"


def test_clusters_reduce_records():
    config = NormalizeConfig()
    records = generate_dataset(SyntheticConfig(n_entities=20, seed=3))
    train, test = _train_test_split(records)
    clf = _fit(train, config)
    result = NormalizationService(config, clf).run(test)
    # дедупликация должна сократить число записей
    assert len(result.clusters) < result.total_records
    assert result.duplicates_removed > 0


def test_canonical_assigned_for_every_cluster():
    config = NormalizeConfig()
    records = generate_dataset(SyntheticConfig(n_entities=12, seed=5))
    train, test = _train_test_split(records)
    clf = _fit(train, config)
    result = NormalizationService(config, clf).run(test)
    assert all(c.canonical_id is not None for c in result.clusters)
    assert all(c.canonical_value for c in result.clusters)


def test_empty_input_safe():
    config = NormalizeConfig()
    records = generate_dataset(SyntheticConfig(n_entities=12, seed=5))
    clf = _fit(records, config)
    result = NormalizationService(config, clf).run([])
    assert result.total_records == 0
    assert result.clusters == []
