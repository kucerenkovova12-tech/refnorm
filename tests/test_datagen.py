"""Тесты генератора синтетических данных."""

from __future__ import annotations

from refnorm.datagen import SyntheticConfig, generate_dataset


def test_deterministic_with_seed():
    a = generate_dataset(SyntheticConfig(n_entities=10, seed=1))
    b = generate_dataset(SyntheticConfig(n_entities=10, seed=1))
    assert [r.value for r in a] == [r.value for r in b]


def test_gold_clusters_assigned():
    records = generate_dataset(SyntheticConfig(n_entities=10, seed=1))
    assert all(r.gold_cluster is not None for r in records)
    assert len({r.gold_cluster for r in records}) == 10


def test_has_duplicates():
    records = generate_dataset(SyntheticConfig(n_entities=10, seed=1))
    # хотя бы у одной сущности больше одной записи
    from collections import Counter
    counts = Counter(r.gold_cluster for r in records)
    assert max(counts.values()) > 1


def test_n_entities_limit():
    records = generate_dataset(SyntheticConfig(n_entities=5, seed=2))
    assert len({r.gold_cluster for r in records}) == 5
